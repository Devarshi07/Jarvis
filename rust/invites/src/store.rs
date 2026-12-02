//! webui-data/invites.db, opened per operation like the Python `db()` context manager
//! (autocommit, 10 s busy timeout), with SQLite values kept as Python would see them.

use std::path::{Path, PathBuf};
use std::time::Duration;

use rusqlite::types::{ToSqlOutput, Value as SqlValue, ValueRef};
use rusqlite::{params_from_iter, Connection, ToSql};
use serde_json::Value;

use crate::{pyjson, Fail};

/// A column value as `sqlite3` hands it to Python.
#[derive(Clone, Debug, PartialEq)]
pub enum PyVal {
    None,
    Int(i64),
    Float(f64),
    Str(String),
    Bytes(Vec<u8>),
}

impl ToSql for PyVal {
    fn to_sql(&self) -> rusqlite::Result<ToSqlOutput<'_>> {
        Ok(match self {
            PyVal::None => ToSqlOutput::Owned(SqlValue::Null),
            PyVal::Int(i) => ToSqlOutput::Owned(SqlValue::Integer(*i)),
            PyVal::Float(f) => ToSqlOutput::Owned(SqlValue::Real(*f)),
            PyVal::Str(s) => ToSqlOutput::Borrowed(ValueRef::Text(s.as_bytes())),
            PyVal::Bytes(b) => ToSqlOutput::Borrowed(ValueRef::Blob(b)),
        })
    }
}

impl PyVal {
    fn from_ref(v: ValueRef<'_>) -> Result<PyVal, Fail> {
        Ok(match v {
            ValueRef::Null => PyVal::None,
            ValueRef::Integer(i) => PyVal::Int(i),
            ValueRef::Real(f) => PyVal::Float(f),
            ValueRef::Text(t) => PyVal::Str(
                String::from_utf8(t.to_vec()).map_err(|_| Fail::internal("Could not decode to UTF-8 column"))?,
            ),
            ValueRef::Blob(b) => PyVal::Bytes(b.to_vec()),
        })
    }

    /// Binding a `json.loads` value as an sqlite3 parameter (lists/dicts and huge ints raise).
    pub fn from_json(v: &Value) -> Result<PyVal, Fail> {
        Ok(match v {
            Value::Null => PyVal::None,
            Value::Bool(b) => PyVal::Int(*b as i64),
            Value::Number(n) => match (n.as_i64(), n.as_u64(), n.as_f64()) {
                (Some(i), _, _) => PyVal::Int(i),
                (None, Some(_), _) => return Err(Fail::internal("Python int too large to convert to SQLite INTEGER")),
                (_, _, Some(f)) => PyVal::Float(f),
                _ => return Err(Fail::internal("unsupported number")),
            },
            Value::String(s) => PyVal::Str(s.clone()),
            _ => return Err(Fail::internal("Error binding parameter: type is not supported")),
        })
    }

    pub fn truthy(&self) -> bool {
        match self {
            PyVal::None => false,
            PyVal::Int(i) => *i != 0,
            PyVal::Float(f) => *f != 0.0,
            PyVal::Str(s) => !s.is_empty(),
            PyVal::Bytes(b) => !b.is_empty(),
        }
    }

    /// `str(v)`.
    pub fn py_str(&self) -> String {
        match self {
            PyVal::None => "None".into(),
            PyVal::Int(i) => i.to_string(),
            PyVal::Float(f) => pyjson::float_repr(*f),
            PyVal::Str(s) => s.clone(),
            PyVal::Bytes(b) => {
                let inner: String = b
                    .iter()
                    .map(|&c| match c {
                        b'\\' => "\\\\".to_string(),
                        b'\'' => "\\'".to_string(),
                        b'\t' => "\\t".to_string(),
                        b'\n' => "\\n".to_string(),
                        b'\r' => "\\r".to_string(),
                        0x20..=0x7e => (c as char).to_string(),
                        _ => format!("\\x{c:02x}"),
                    })
                    .collect();
                format!("b'{inner}'")
            }
        }
    }

    /// Dict-key identity (`1 == 1.0`, but `1 != "1"`).
    pub fn key(&self) -> String {
        match self {
            PyVal::None => "N".into(),
            PyVal::Int(i) => format!("n{i}"),
            PyVal::Float(f) if f.fract() == 0.0 && f.abs() < 9.2e18 => format!("n{}", *f as i64),
            PyVal::Float(f) => format!("f{}", f.to_bits()),
            PyVal::Str(s) => format!("s{s}"),
            PyVal::Bytes(b) => format!("b{}", hex::encode(b)),
        }
    }

    /// The value as FastAPI's `jsonable_encoder` + `json.dumps(allow_nan=False)` would emit it.
    pub fn to_json(&self) -> Result<Value, Fail> {
        Ok(match self {
            PyVal::None => Value::Null,
            PyVal::Int(i) => Value::from(*i),
            PyVal::Float(f) => {
                Value::Number(serde_json::Number::from_f64(*f).ok_or_else(|| Fail::internal("Out of range float values are not JSON compliant"))?)
            }
            PyVal::Str(s) => Value::String(s.clone()),
            PyVal::Bytes(b) => Value::String(String::from_utf8(b.clone()).map_err(|_| Fail::internal("bytes not utf-8"))?),
        })
    }
}

/// A row as `dict(sqlite3.Row)`: column names in table order.
pub type Row = Vec<(String, PyVal)>;

pub fn get<'a>(row: &'a Row, col: &str) -> Result<&'a PyVal, Fail> {
    row.iter().find(|(k, _)| k == col).map(|(_, v)| v).ok_or_else(|| Fail::internal(format!("KeyError: {col}")))
}

fn num(v: &PyVal) -> Option<f64> {
    match v {
        PyVal::Int(i) => Some(*i as f64),
        PyVal::Float(f) => Some(*f),
        _ => None,
    }
}

/// `a >= b` with Python's typing rules (TypeError → 500).
fn py_ge(a: &PyVal, b: &PyVal) -> Result<bool, Fail> {
    match (a, b) {
        (PyVal::Int(x), PyVal::Int(y)) => Ok(x >= y),
        (PyVal::Str(x), PyVal::Str(y)) => Ok(x >= y),
        (PyVal::Bytes(x), PyVal::Bytes(y)) => Ok(x >= y),
        _ => match (num(a), num(b)) {
            (Some(x), Some(y)) => Ok(x >= y),
            _ => Err(Fail::internal("TypeError: '>=' not supported")),
        },
    }
}

/// `invite_status(row)`.
pub fn invite_status(row: Option<&Row>, now: f64) -> Result<&'static str, Fail> {
    let Some(row) = row else { return Ok("unknown") };
    if get(row, "revoked")?.truthy() {
        return Ok("revoked");
    }
    let exp = get(row, "expires_at")?;
    if exp.truthy() {
        match num(exp) {
            Some(e) if e < now => return Ok("expired"),
            Some(_) => {}
            None => return Err(Fail::internal("TypeError: '<' not supported")),
        }
    }
    if py_ge(get(row, "uses")?, get(row, "max_uses")?)? {
        return Ok("used up");
    }
    Ok("active")
}

pub struct Db {
    path: PathBuf,
}

const SCHEMA: &str = "
        CREATE TABLE IF NOT EXISTS invites (
            code TEXT PRIMARY KEY, note TEXT, created_by TEXT, created_at INTEGER,
            expires_at INTEGER, max_uses INTEGER, uses INTEGER DEFAULT 0, revoked INTEGER DEFAULT 0);
        CREATE TABLE IF NOT EXISTS redemptions (
            code TEXT, email TEXT, name TEXT, used_at INTEGER);
        ";

impl Db {
    /// `init_db()`.
    pub fn init(path: &Path) -> anyhow::Result<Db> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let db = Db { path: path.to_path_buf() };
        db.conn()?.execute_batch(SCHEMA)?;
        Ok(db)
    }

    fn conn(&self) -> rusqlite::Result<Connection> {
        let c = Connection::open(&self.path)?;
        c.busy_timeout(Duration::from_secs(10))?;
        Ok(c)
    }

    fn query(&self, sql: &str, params: &[&dyn ToSql]) -> Result<Vec<Row>, Fail> {
        let c = self.conn().map_err(Fail::db)?;
        let mut st = c.prepare(sql).map_err(Fail::db)?;
        let names: Vec<String> = st.column_names().iter().map(|s| s.to_string()).collect();
        let mut rows = st.query(params_from_iter(params.iter())).map_err(Fail::db)?;
        let mut out = Vec::new();
        while let Some(r) = rows.next().map_err(Fail::db)? {
            let mut row = Vec::with_capacity(names.len());
            for (i, n) in names.iter().enumerate() {
                row.push((n.clone(), PyVal::from_ref(r.get_ref(i).map_err(Fail::db)?)?));
            }
            out.push(row);
        }
        Ok(out)
    }

    pub fn execute(&self, sql: &str, params: &[&dyn ToSql]) -> Result<usize, Fail> {
        let c = self.conn().map_err(Fail::db)?;
        c.execute(sql, params_from_iter(params.iter())).map_err(Fail::db)
    }

    pub fn get_invite(&self, code: &PyVal) -> Result<Option<Row>, Fail> {
        Ok(self.query("SELECT * FROM invites WHERE code = ?", &[code])?.into_iter().next())
    }

    pub fn list_invites(&self) -> Result<Vec<Row>, Fail> {
        self.query("SELECT * FROM invites ORDER BY created_at DESC LIMIT 500", &[])
    }

    pub fn list_redemptions(&self) -> Result<Vec<Row>, Fail> {
        self.query("SELECT code, email, name, used_at FROM redemptions ORDER BY used_at", &[])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(revoked: PyVal, exp: PyVal, uses: PyVal, max: PyVal) -> Row {
        vec![
            ("code".into(), PyVal::Str("c".into())),
            ("expires_at".into(), exp),
            ("max_uses".into(), max),
            ("uses".into(), uses),
            ("revoked".into(), revoked),
        ]
    }

    #[test]
    fn statuses() {
        use PyVal::*;
        let now = 1000.5;
        assert_eq!(invite_status(Option::None, now).unwrap(), "unknown");
        assert_eq!(invite_status(Some(&row(Int(1), Int(2000), Int(0), Int(1))), now).unwrap(), "revoked");
        assert_eq!(invite_status(Some(&row(Int(0), Int(1000), Int(0), Int(1))), now).unwrap(), "expired");
        assert_eq!(invite_status(Some(&row(Int(0), Int(1001), Int(1), Int(1))), now).unwrap(), "used up");
        assert_eq!(invite_status(Some(&row(Int(0), Int(1001), Int(0), Int(1))), now).unwrap(), "active");
        assert_eq!(invite_status(Some(&row(None, None, Int(0), Int(1))), now).unwrap(), "active");
        assert_eq!(invite_status(Some(&row(Int(0), Int(0), Int(0), Int(1))), now).unwrap(), "active");
        assert!(invite_status(Some(&row(Int(0), None, Int(0), None)), now).is_err());
        assert!(invite_status(Some(&row(Int(0), Str("x".into()), Int(0), Int(1))), now).is_err());
        assert_eq!(invite_status(Some(&row(Str("".into()), None, Str("b".into()), Str("a".into()))), now).unwrap(), "used up");
    }

    #[test]
    fn values_like_python() {
        assert_eq!(PyVal::Float(2.0).py_str(), "2.0");
        assert_eq!(PyVal::None.py_str(), "None");
        assert_eq!(PyVal::Bytes(b"a'\x01".to_vec()).py_str(), "b'a\\'\\x01'");
        assert_eq!(PyVal::Int(1).key(), PyVal::Float(1.0).key());
        assert_ne!(PyVal::Int(1).key(), PyVal::Str("1".into()).key());
        assert!(PyVal::Float(f64::INFINITY).to_json().is_err());
    }

    #[test]
    fn db_roundtrip_and_init_idempotent() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("sub").join("invites.db");
        let db = Db::init(&path).unwrap();
        let db2 = Db::init(&path).unwrap();
        db.execute(
            "INSERT INTO invites (code, note, created_by, created_at, expires_at, max_uses) VALUES (?, ?, ?, ?, ?, ?)",
            &[&"abc", &"n", &PyVal::None, &1i64, &2i64, &1i64],
        )
        .unwrap();
        let r = db2.get_invite(&PyVal::Str("abc".into())).unwrap().unwrap();
        let names: Vec<&str> = r.iter().map(|(k, _)| k.as_str()).collect();
        assert_eq!(names, ["code", "note", "created_by", "created_at", "expires_at", "max_uses", "uses", "revoked"]);
        assert_eq!(get(&r, "uses").unwrap(), &PyVal::Int(0));
        assert!(db.get_invite(&PyVal::Str("nope".into())).unwrap().is_none());
    }
}
