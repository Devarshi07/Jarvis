//! Named, per-user API keys (port of services/api_keys/store.py). Shared by the service and the CLI.
//!
//! Key format:  llm_<id>_<secret>
//!   id      8 hex chars, public (shown in lists, logs and the audit trail)
//!   secret  43 chars of url-safe base64 (32 random bytes): never stored
//! Only sha256(full key) is stored (hex), so a leaked database or backup holds no usable keys. A plain
//! hash is enough because the secret is 256 random bits. Same database file, schema and scheme as the
//! Python store: keys created by either one work with the other.

use std::path::PathBuf;
use std::time::Duration;

use base64::Engine;
use rand::RngCore;
use rusqlite::types::Value;
use rusqlite::{params_from_iter, Connection, OpenFlags, OptionalExtension};
use sha2::{Digest, Sha256};
use subtle::ConstantTimeEq;

use crate::py::{self, PyError, PyStr, PyVal};

pub const EXPIRY_DAYS: [(&str, Option<i64>); 5] =
    [("7", Some(7)), ("30", Some(30)), ("90", Some(90)), ("365", Some(365)), ("never", None)];
pub const ACTIVE_ROLES: [&str; 2] = ["user", "admin"]; // Open WebUI roles allowed to use keys

const SCHEMA: &str = "
        CREATE TABLE IF NOT EXISTS keys (
            id          TEXT PRIMARY KEY,
            user_id     TEXT NOT NULL,
            name        TEXT NOT NULL,
            hash        TEXT NOT NULL,
            created_at  INTEGER NOT NULL,
            expires_at  INTEGER,
            revoked_at  INTEGER,
            revoked_by  TEXT,
            last_used   INTEGER,
            uses        INTEGER NOT NULL DEFAULT 0
        );
        CREATE INDEX IF NOT EXISTS keys_user ON keys(user_id);
        ";

/// Anything the Python store would raise that is not a user-facing validation error.
#[derive(Debug, thiserror::Error)]
#[error("{0}")]
pub struct StoreError(pub String);

impl From<rusqlite::Error> for StoreError {
    fn from(e: rusqlite::Error) -> Self {
        StoreError(format!("sqlite: {e}"))
    }
}

impl From<PyError> for StoreError {
    fn from(e: PyError) -> Self {
        StoreError(e.0)
    }
}

impl From<std::io::Error> for StoreError {
    fn from(e: std::io::Error) -> Self {
        StoreError(format!("io: {e}"))
    }
}

pub type Result<T> = std::result::Result<T, StoreError>;

/// `create()` outcome: a user-facing validation error (KeyError_ in Python) or the new key.
pub enum Created {
    Invalid(String),
    Ok { key: String, row: PyVal },
}

/// One row of the keys table, columns in schema order (sqlite3.Row equivalent).
#[derive(Clone, Debug)]
pub struct Row(pub Vec<(String, Value)>);

impl Row {
    pub fn get(&self, col: &str) -> &Value {
        self.0.iter().find(|(c, _)| c == col).map(|(_, v)| v).unwrap_or(&Value::Null)
    }
    /// A TEXT column as a Rust string (the id / user_id columns, always TEXT in practice).
    pub fn text(&self, col: &str) -> Result<String> {
        match self.get(col) {
            Value::Text(s) => Ok(s.clone()),
            other => Err(StoreError(format!("column {col} is not text: {other:?}"))),
        }
    }
}

pub fn to_pyval(v: &Value) -> PyVal {
    match v {
        Value::Null => PyVal::None,
        Value::Integer(i) => PyVal::int(*i),
        Value::Real(f) => PyVal::Float(*f),
        Value::Text(s) => PyVal::str(s.clone()),
        Value::Blob(b) => PyVal::Bytes(b.clone()),
    }
}

fn truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Integer(i) => *i != 0,
        Value::Real(f) => *f != 0.0,
        Value::Text(s) => !s.is_empty(),
        Value::Blob(b) => !b.is_empty(),
    }
}

/// time.time()
fn now_f64() -> f64 {
    llm_common::now_f64()
}

/// int(time.time())
pub fn now_int() -> i64 {
    now_f64().floor() as i64
}

/// "active" | "expired" | "revoked"
pub fn status(row: &Row) -> Result<&'static str> {
    if truthy(row.get("revoked_at")) {
        return Ok("revoked");
    }
    let exp = row.get("expires_at");
    if truthy(exp) {
        let expired = match exp {
            Value::Integer(i) => (*i as f64) <= now_f64(),
            Value::Real(f) => *f <= now_f64(),
            _ => return Err(StoreError("TypeError: '<=' not supported for expires_at".into())),
        };
        if expired {
            return Ok("expired");
        }
    }
    Ok("active")
}

/// The row as the API and the CLI show it (no hash, no revoked_by).
pub fn public(row: &Row) -> Result<PyVal> {
    let mut items: Vec<(&str, PyVal)> = ["id", "user_id", "name", "created_at", "expires_at", "revoked_at", "last_used", "uses"]
        .iter()
        .map(|c| (*c, to_pyval(row.get(c))))
        .collect();
    let id_str = to_pyval(row.get("id")).to_pystr();
    items.push(("prefix", PyVal::Str(PyStr { s: format!("llm_{}_…", id_str.s), raw: id_str.raw.clone() })));
    items.push(("status", PyVal::str(status(row)?)));
    Ok(PyVal::dict(items))
}

/// sha256(key) as lowercase hex.
pub fn hash_key(key: &str) -> String {
    hex::encode(Sha256::digest(key.as_bytes()))
}

/// `KEY_RE = ^llm_([0-9a-f]{8})_([A-Za-z0-9_-]{43})$`; returns the id.
pub fn parse_key(key: &str) -> Option<&str> {
    let b = key.as_bytes();
    // Python's `$` also matches before a trailing "\n"; such a key can never hash-match, so the result
    // (None) is the same either way and the trailing newline needs no special case.
    if b.len() != 56 || !key.starts_with("llm_") || b[12] != b'_' {
        return None;
    }
    let id_ok = b[4..12].iter().all(|c| matches!(c, b'0'..=b'9' | b'a'..=b'f'));
    let secret_ok = b[13..].iter().all(|c| c.is_ascii_alphanumeric() || *c == b'_' || *c == b'-');
    (id_ok && secret_ok).then(|| &key[4..12])
}

/// `NAME_RE = ^[\w .@:/+()-]{1,40}$` (Python's Unicode-aware \w).
pub fn name_ok(name: &str) -> bool {
    let n = name.chars().count();
    (1..=40).contains(&n) && name.chars().all(|c| py::is_word(c) || " .@:/+()-".contains(c))
}

/// A new key: (id, full key). `secrets.token_hex(4)` and `secrets.token_urlsafe(32)` equivalents.
pub fn generate(id: Option<String>) -> (String, String) {
    let mut rng = rand::rngs::OsRng;
    let kid = id.unwrap_or_else(|| {
        let mut b = [0u8; 4];
        rng.fill_bytes(&mut b);
        hex::encode(b)
    });
    let mut secret = [0u8; 32];
    rng.fill_bytes(&mut secret);
    let key = format!("llm_{kid}_{}", base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(secret));
    (kid, key)
}

fn new_id() -> String {
    let mut b = [0u8; 4];
    rand::rngs::OsRng.fill_bytes(&mut b);
    hex::encode(b)
}

#[derive(Clone, Debug)]
pub struct Store {
    pub db_path: PathBuf,
    pub webui_db: PathBuf,
    pub max_per_user: i64,
}

impl Store {
    /// Paths and limits from the environment, exactly as store.py reads them.
    pub fn from_env() -> anyhow::Result<Store> {
        let root = llm_common::root();
        let db_path = std::env::var_os("APIKEYS_DB").map(PathBuf::from).unwrap_or_else(|| root.join("webui-data").join("apikeys.db"));
        let webui_db = std::env::var_os("WEBUI_DB").map(PathBuf::from).unwrap_or_else(|| root.join("webui-data").join("webui.db"));
        let raw = llm_common::env_or("APIKEYS_MAX_PER_USER", "10");
        let max_per_user = py::parse_int(&raw)
            .ok_or_else(|| anyhow::anyhow!("ValueError: invalid literal for int() with base 10: {}", py::repr_str(&raw)))?;
        Ok(Store { db_path, webui_db, max_per_user })
    }

    fn con(&self) -> Result<Connection> {
        let con = Connection::open(&self.db_path)?; // autocommit; explicit BEGIN where needed
        con.busy_timeout(Duration::from_secs(10))?;
        Ok(con)
    }

    pub fn init(&self) -> Result<()> {
        if let Some(dir) = self.db_path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        self.con()?.execute_batch(SCHEMA)?;
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&self.db_path, std::fs::Permissions::from_mode(0o600))?;
        Ok(())
    }

    fn rows(con: &Connection, sql: &str, params: Vec<Value>) -> Result<Vec<Row>> {
        let mut st = con.prepare(sql)?;
        let cols: Vec<String> = st.column_names().iter().map(|s| s.to_string()).collect();
        let rows = st.query_map(params_from_iter(params), |r| {
            let mut out = Vec::with_capacity(cols.len());
            for (i, c) in cols.iter().enumerate() {
                out.push((c.clone(), r.get::<_, Value>(i)?));
            }
            Ok(Row(out))
        })?;
        Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
    }

    /// Returns the full key (shown once, never stored) and the public row, or a validation message.
    pub fn create(&self, user_id: &str, name: &PyStr, expiry: &PyStr) -> Result<Created> {
        let name_s = py::strip(&name.s);
        if name.raw.is_some() || !name_ok(name_s) {
            return Ok(Created::Invalid(
                "name must be 1-40 characters (letters, digits, spaces and . _ - @ : / + ( ))".into(),
            ));
        }
        let days = match EXPIRY_DAYS.iter().find(|(k, _)| expiry.raw.is_none() && *k == expiry.s) {
            Some((_, d)) => *d,
            None => {
                let all: Vec<&str> = EXPIRY_DAYS.iter().map(|(k, _)| *k).collect();
                return Ok(Created::Invalid(format!("expiry must be one of: {}", all.join(", "))));
            }
        };
        let now = now_int();
        let con = self.con()?;
        con.execute_batch("BEGIN IMMEDIATE")?;
        let mut live = Vec::new();
        for r in Self::rows(&con, "SELECT * FROM keys WHERE user_id=? AND revoked_at IS NULL", vec![Value::Text(user_id.into())])? {
            if status(&r)? == "active" {
                live.push(r);
            }
        }
        if live.len() as i64 >= self.max_per_user {
            con.execute_batch("ROLLBACK")?;
            return Ok(Created::Invalid(format!("limit of {} active keys reached; revoke one first", self.max_per_user)));
        }
        let lname = name_s.to_lowercase();
        for r in &live {
            if r.text("name")?.to_lowercase() == lname {
                con.execute_batch("ROLLBACK")?;
                return Ok(Created::Invalid(format!("you already have an active key named \"{name_s}\"")));
            }
        }
        let kid = loop {
            let kid = new_id();
            let taken: Option<i64> = con.query_row("SELECT 1 FROM keys WHERE id=?", [&kid], |r| r.get(0)).optional()?;
            if taken.is_none() {
                break kid;
            }
        };
        let (_, key) = generate(Some(kid.clone()));
        let expires = days.map(|d| Value::Integer(now + d * 86400)).unwrap_or(Value::Null);
        con.execute(
            "INSERT INTO keys (id, user_id, name, hash, created_at, expires_at) VALUES (?,?,?,?,?,?)",
            params_from_iter([
                Value::Text(kid.clone()),
                Value::Text(user_id.into()),
                Value::Text(name_s.into()),
                Value::Text(hash_key(&key)),
                Value::Integer(now),
                expires,
            ]),
        )?;
        con.execute_batch("COMMIT")?;
        let row = Self::rows(&con, "SELECT * FROM keys WHERE id=?", vec![Value::Text(kid)])?
            .into_iter()
            .next()
            .ok_or_else(|| StoreError("created row vanished".into()))?;
        Ok(Created::Ok { key, row: public(&row)? })
    }

    /// Raw rows; `user_id` None or "" (falsy in Python) lists everyone's keys.
    pub fn list_rows(&self, user_id: Option<&str>) -> Result<Vec<Row>> {
        let con = self.con()?;
        match user_id {
            Some(u) if !u.is_empty() => {
                Self::rows(&con, "SELECT * FROM keys WHERE user_id=? ORDER BY created_at DESC", vec![Value::Text(u.into())])
            }
            _ => Self::rows(&con, "SELECT * FROM keys ORDER BY user_id, created_at DESC", vec![]),
        }
    }

    /// `list_keys()`: public rows (with include_dead=false only the active ones).
    pub fn list_keys(&self, user_id: Option<&str>, include_dead: bool) -> Result<Vec<PyVal>> {
        let mut out = Vec::new();
        for r in self.list_rows(user_id)? {
            let p = public(&r)?;
            if include_dead || p.get("status").and_then(|s| s.as_str()).map(|s| s.s == "active").unwrap_or(false) {
                out.push(p);
            }
        }
        Ok(out)
    }

    /// Revoke one key. With a (non-empty) user_id, only if that user owns it.
    pub fn revoke(&self, key_id: &str, by: &str, user_id: Option<&str>) -> Result<bool> {
        let mut q = String::from("UPDATE keys SET revoked_at=?, revoked_by=? WHERE id=? AND revoked_at IS NULL");
        let mut args = vec![Value::Integer(now_int()), Value::Text(by.into()), Value::Text(key_id.into())];
        if let Some(u) = user_id.filter(|u| !u.is_empty()) {
            q.push_str(" AND user_id=?");
            args.push(Value::Text(u.into()));
        }
        Ok(self.con()?.execute(&q, params_from_iter(args))? == 1)
    }

    pub fn revoke_user(&self, user_id: &str, by: &str) -> Result<usize> {
        Ok(self.con()?.execute(
            "UPDATE keys SET revoked_at=?, revoked_by=? WHERE user_id=? AND revoked_at IS NULL",
            params_from_iter([Value::Integer(now_int()), Value::Text(by.into()), Value::Text(user_id.into())]),
        )?)
    }

    /// The key's row if the key is valid and active; else None.
    pub fn verify(&self, key: &str) -> Result<Option<Row>> {
        let Some(kid) = parse_key(key) else { return Ok(None) };
        let con = self.con()?;
        let Some(row) = Self::rows(&con, "SELECT * FROM keys WHERE id=?", vec![Value::Text(kid.into())])?.into_iter().next() else {
            return Ok(None);
        };
        let stored = match row.get("hash") {
            Value::Text(h) => h.clone(),
            _ => return Err(StoreError("TypeError: unsupported operand types for compare_digest()".into())),
        };
        if !stored.is_ascii() {
            return Err(StoreError("TypeError: comparing strings with non-ASCII characters is not supported".into()));
        }
        let ok = bool::from(stored.as_bytes().ct_eq(hash_key(key).as_bytes()));
        if !ok || status(&row)? != "active" {
            return Ok(None);
        }
        Ok(Some(row))
    }

    pub fn touch(&self, key_id: &str) -> Result<()> {
        self.con()?.execute(
            "UPDATE keys SET last_used=?, uses=uses+1 WHERE id=?",
            params_from_iter([Value::Integer(now_int()), Value::Text(key_id.into())]),
        )?;
        Ok(())
    }

    // ------------------------------------------------------------ Open WebUI users (read-only)
    fn webui_con(&self) -> Result<Connection> {
        let uri = format!("file:{}?mode=ro", self.webui_db.to_string_lossy());
        let con = Connection::open_with_flags(uri, OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_URI)?;
        con.busy_timeout(Duration::from_secs(5))?;
        Ok(con)
    }

    /// id, name, email, role straight from Open WebUI's database, opened read-only.
    pub fn webui_user(&self, user_id: &str) -> Result<Option<Row>> {
        let con = self.webui_con()?;
        Ok(Self::rows(&con, "SELECT id, name, email, role FROM \"user\" WHERE id=?", vec![Value::Text(user_id.into())])?
            .into_iter()
            .next())
    }

    pub fn webui_user_by_email(&self, email: &str) -> Result<Option<Row>> {
        let con = self.webui_con()?;
        Ok(Self::rows(
            &con,
            "SELECT id, name, email, role FROM \"user\" WHERE lower(email)=lower(?)",
            vec![Value::Text(email.into())],
        )?
        .into_iter()
        .next())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FIXED_HASH: &str = "9ac139a8f9aaa47fa88086cf6944976eedca0286b892309a4df7e483da88c53a";

    fn tmp_store(max: i64) -> (tempfile::TempDir, Store) {
        let dir = tempfile::tempdir().unwrap();
        let store = Store { db_path: dir.path().join("k.db"), webui_db: dir.path().join("w.db"), max_per_user: max };
        store.init().unwrap();
        (dir, store)
    }

    #[test]
    fn key_format_and_hash() {
        let (kid, key) = generate(None);
        assert_eq!(kid.len(), 8);
        assert_eq!(key.len(), 56);
        assert_eq!(parse_key(&key), Some(kid.as_str()));
        assert!(key[13..].bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_' || c == b'-'));
        // hashlib.sha256(key.encode()).hexdigest(), checked against Python for these inputs
        assert_eq!(hash_key("abc"), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        assert_eq!(hash_key(&format!("llm_00000000_{}", "A".repeat(43))), FIXED_HASH);
        for bad in [
            "",
            "llm_",
            &key[..55],
            &format!("{key}x"),
            &key.replacen("llm_", "LLM_", 1),
            &format!("llm_0000000G_{}", "A".repeat(43)),
            &format!("llm_00000000_{}=", "A".repeat(42)),
            &format!("llm_00000000-{}", "A".repeat(43)),
        ] {
            assert_eq!(parse_key(bad), None, "{bad}");
        }
    }

    #[test]
    fn names() {
        for ok in ["laptop", "home-server", "a b.c@d:e/f+(g)_h", "café", "日本語", &"x".repeat(40)] {
            assert!(name_ok(ok), "{ok}");
        }
        for bad in ["", &"x".repeat(41), "a,b", "a\nb", "<x>", "a\u{300}", "tab\there"] {
            assert!(!name_ok(bad), "{bad}");
        }
    }

    #[test]
    fn create_verify_revoke() {
        let (_d, s) = tmp_store(2);
        let Created::Ok { key, row } = s.create("u1", &PyStr::new("  laptop "), &PyStr::new("7")).unwrap() else { panic!() };
        assert_eq!(row.get("name"), Some(&PyVal::str("laptop")));
        assert_eq!(row.get("status"), Some(&PyVal::str("active")));
        let id = parse_key(&key).unwrap().to_string();
        assert_eq!(row.get("prefix"), Some(&PyVal::str(format!("llm_{id}_…"))));
        // only the hash is stored
        let raw: String = Connection::open(&s.db_path).unwrap().query_row("SELECT hash FROM keys", [], |r| r.get(0)).unwrap();
        assert_eq!(raw, hash_key(&key));
        assert!(!raw.contains(&key[13..]));
        // auth
        let r = s.verify(&key).unwrap().expect("valid key");
        assert_eq!(r.text("user_id").unwrap(), "u1");
        let mut wrong = key.clone().into_bytes();
        wrong[20] = if wrong[20] == b'A' { b'B' } else { b'A' };
        assert!(s.verify(std::str::from_utf8(&wrong).unwrap()).unwrap().is_none());
        assert!(s.verify("llm_deadbeef_xyz").unwrap().is_none());
        // duplicate names are refused case-insensitively, the limit applies
        assert!(matches!(s.create("u1", &PyStr::new("LAPTOP"), &PyStr::new("90")).unwrap(), Created::Invalid(m) if m.contains("already have")));
        assert!(matches!(s.create("u1", &PyStr::new("x"), &PyStr::new("5")).unwrap(), Created::Invalid(m) if m == "expiry must be one of: 7, 30, 90, 365, never"));
        assert!(matches!(s.create("u1", &PyStr::new("b,c"), &PyStr::new("7")).unwrap(), Created::Invalid(m) if m.starts_with("name must be")));
        assert!(matches!(s.create("u1", &PyStr::new("two"), &PyStr::new("never")).unwrap(), Created::Ok { .. }));
        assert!(matches!(s.create("u1", &PyStr::new("three"), &PyStr::new("7")).unwrap(), Created::Invalid(m) if m.starts_with("limit of 2")));
        // owners only revoke their own keys; revoked keys stop authenticating
        assert!(!s.revoke(&id, "user:u2", Some("u2")).unwrap());
        assert!(s.revoke(&id, "user:u1", Some("u1")).unwrap());
        assert!(!s.revoke(&id, "user:u1", Some("u1")).unwrap());
        assert!(s.verify(&key).unwrap().is_none());
        assert_eq!(s.list_keys(Some("u1"), false).unwrap().len(), 1);
        assert_eq!(s.list_keys(Some("u1"), true).unwrap().len(), 2);
        assert_eq!(s.revoke_user("u1", "admin-cli").unwrap(), 1);
    }

    #[test]
    fn expired_key_fails() {
        let (_d, s) = tmp_store(10);
        let Created::Ok { key, .. } = s.create("u1", &PyStr::new("old"), &PyStr::new("7")).unwrap() else { panic!() };
        Connection::open(&s.db_path).unwrap().execute("UPDATE keys SET expires_at=?", [now_int() - 1]).unwrap();
        assert!(s.verify(&key).unwrap().is_none());
        assert_eq!(s.list_keys(None, true).unwrap()[0].get("status"), Some(&PyVal::str("expired")));
        s.touch(parse_key(&key).unwrap()).unwrap();
    }
}
