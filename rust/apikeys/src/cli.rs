//! Admin CLI for named API keys (port of services/api_keys/cli.py): `llm-apikeys cli ...`
//!
//!   list [--all] [--user EMAIL]       active keys (--all: also expired/revoked)
//!   create EMAIL NAME [--expiry 90]   create a key for a user (prints it once)
//!   revoke KEY_ID                     revoke one key (the 8-hex id, or llm_<id>_…)
//!   revoke-user EMAIL                 revoke every key a user has
//!
//! Argument handling is a port of Python 3.12's argparse algorithm for exactly these parsers (prefix
//! abbreviations, `--opt=value`, `--`, error and help texts, exit codes 0/1/2), so the output matches.

use std::collections::HashMap;
use std::ffi::OsString;
use std::process::ExitCode;

use crate::py::{self, PyStr, PyVal};
use crate::store::{self, Created, Store};

const MAIN_USAGE: &str = "usage: keys.sh [-h] {list,create,revoke,revoke-user} ...\n";
const MAIN_HELP: &str = "usage: keys.sh [-h] {list,create,revoke,revoke-user} ...

Manage named API keys

positional arguments:
  {list,create,revoke,revoke-user}

options:
  -h, --help            show this help message and exit
";
const LIST_USAGE: &str = "usage: keys.sh list [-h] [--all] [--user USER]\n";
const LIST_HELP: &str = "usage: keys.sh list [-h] [--all] [--user USER]

options:
  -h, --help   show this help message and exit
  --all
  --user USER
";
const CREATE_USAGE: &str = "usage: keys.sh create [-h] [--expiry {7,30,90,365,never}] email name\n";
const CREATE_HELP: &str = "usage: keys.sh create [-h] [--expiry {7,30,90,365,never}] email name

positional arguments:
  email
  name

options:
  -h, --help            show this help message and exit
  --expiry {7,30,90,365,never}
";
const REVOKE_USAGE: &str = "usage: keys.sh revoke [-h] key_id\n";
const REVOKE_HELP: &str = "usage: keys.sh revoke [-h] key_id

positional arguments:
  key_id

options:
  -h, --help  show this help message and exit
";
const REVOKE_USER_USAGE: &str = "usage: keys.sh revoke-user [-h] email\n";
const REVOKE_USER_HELP: &str = "usage: keys.sh revoke-user [-h] email

positional arguments:
  email

options:
  -h, --help  show this help message and exit
";

const EXPIRY_CHOICES: &[&str] = &["7", "30", "90", "365", "never"];
const COMMANDS: &[&str] = &["list", "create", "revoke", "revoke-user"];

// ------------------------------------------------------------------------------------------ mini argparse
#[derive(Clone, Copy, PartialEq, Debug)]
enum Kind {
    Help,
    StoreTrue,
    Store,
    Positional,
    Parser,
}

struct Action {
    kind: Kind,
    strings: &'static [&'static str],
    dest: &'static str,
    choices: Option<&'static [&'static str]>,
}

impl Action {
    fn name(&self) -> String {
        if self.strings.is_empty() {
            self.dest.to_string()
        } else {
            self.strings.join("/")
        }
    }
    fn nargs_pattern(&self) -> &'static str {
        match self.kind {
            Kind::Help | Kind::StoreTrue => "()",
            Kind::Store => "([A])",
            Kind::Positional => "(-*A-*)",
            Kind::Parser => "(-*A[-AO]*)",
        }
    }
}

struct Parser {
    prog: &'static str,
    usage: &'static str,
    help: &'static str,
    actions: Vec<Action>,
}

const HELP: Action = Action { kind: Kind::Help, strings: &["-h", "--help"], dest: "help", choices: None };

fn parser_for(name: &str) -> Parser {
    let pos = |dest| Action { kind: Kind::Positional, strings: &[], dest, choices: None };
    match name {
        "list" => Parser {
            prog: "keys.sh list",
            usage: LIST_USAGE,
            help: LIST_HELP,
            actions: vec![
                HELP,
                Action { kind: Kind::StoreTrue, strings: &["--all"], dest: "all", choices: None },
                Action { kind: Kind::Store, strings: &["--user"], dest: "user", choices: None },
            ],
        },
        "create" => Parser {
            prog: "keys.sh create",
            usage: CREATE_USAGE,
            help: CREATE_HELP,
            actions: vec![
                HELP,
                pos("email"),
                pos("name"),
                Action { kind: Kind::Store, strings: &["--expiry"], dest: "expiry", choices: Some(EXPIRY_CHOICES) },
            ],
        },
        "revoke" => Parser { prog: "keys.sh revoke", usage: REVOKE_USAGE, help: REVOKE_HELP, actions: vec![HELP, pos("key_id")] },
        "revoke-user" => {
            Parser { prog: "keys.sh revoke-user", usage: REVOKE_USER_USAGE, help: REVOKE_USER_HELP, actions: vec![HELP, pos("email")] }
        }
        _ => Parser {
            prog: "keys.sh",
            usage: MAIN_USAGE,
            help: MAIN_HELP,
            actions: vec![HELP, Action { kind: Kind::Parser, strings: &[], dest: "cmd", choices: Some(COMMANDS) }],
        },
    }
}

/// How parsing ended early: a printed error (exit 2) or printed help (exit 0).
#[derive(Debug, PartialEq)]
enum Exit {
    Code(u8),
}

/// ArgumentError: `argument NAME: msg`, or just msg.
struct ArgError(String);

#[derive(Default, Debug)]
struct Ns {
    values: HashMap<&'static str, Option<String>>,
    flags: HashMap<&'static str, bool>,
    unrecognized: Vec<String>,
}

/// (action index or None for an unknown option, option string, sep, explicit arg)
type OptTuple = (Option<usize>, String, Option<String>, Option<String>);

impl Parser {
    fn option_strings(&self) -> Vec<(&'static str, usize)> {
        let mut out = Vec::new();
        for (i, a) in self.actions.iter().enumerate() {
            for s in a.strings {
                out.push((*s, i));
            }
        }
        out
    }

    fn lookup(&self, s: &str) -> Option<usize> {
        self.option_strings().into_iter().find(|(o, _)| *o == s).map(|(_, i)| i)
    }

    fn parse_optional(&self, arg: &str) -> Option<Vec<OptTuple>> {
        if arg.is_empty() || !arg.starts_with('-') {
            return None;
        }
        if let Some(i) = self.lookup(arg) {
            return Some(vec![(Some(i), arg.to_string(), None, None)]);
        }
        if arg.chars().count() == 1 {
            return None;
        }
        if let Some((os, explicit)) = arg.split_once('=') {
            if let Some(i) = self.lookup(os) {
                return Some(vec![(Some(i), os.to_string(), Some("=".into()), Some(explicit.to_string()))]);
            }
        }
        let (prefix, sep, explicit) = match arg.split_once('=') {
            Some((p, e)) => (p, Some("=".to_string()), Some(e.to_string())),
            None => (arg, None, None),
        };
        let mut result = Vec::new();
        let second_dash = arg.chars().nth(1) == Some('-');
        let short_prefix: String = arg.chars().take(2).collect();
        let short_explicit: String = arg.chars().skip(2).collect();
        for (os, i) in self.option_strings() {
            if second_dash {
                if os.starts_with(prefix) {
                    result.push((Some(i), os.to_string(), sep.clone(), explicit.clone()));
                }
            } else if os == short_prefix {
                result.push((Some(i), os.to_string(), Some(String::new()), Some(short_explicit.clone())));
            } else if os.starts_with(prefix) {
                result.push((Some(i), os.to_string(), sep.clone(), explicit.clone()));
            }
        }
        if !result.is_empty() {
            return Some(result);
        }
        static NEG: once_cell::sync::Lazy<regex::Regex> =
            once_cell::sync::Lazy::new(|| regex::Regex::new(r"^-\d+\n?$|^-\d*\.\d+\n?$").expect("regex"));
        if NEG.is_match(arg) || arg.contains(' ') {
            return None;
        }
        Some(vec![(None, arg.to_string(), None, None)])
    }

    /// parse_known_args: ArgumentErrors become `prog: error:` + exit 2 here, like argparse.
    fn parse_known_args(&self, args: &[String]) -> Result<(Ns, Vec<String>), Exit> {
        match self.parse_inner(args) {
            Ok(r) => Ok(r),
            Err(Ok(ArgError(msg))) => {
                eprint!("{}", self.usage);
                eprintln!("{}: error: {msg}", self.prog);
                Err(Exit::Code(2))
            }
            Err(Err(exit)) => Err(exit),
        }
    }

    fn take_action(&self, ai: usize, args: Vec<String>, ns: &mut Ns, seen: &mut Vec<usize>) -> Result<(), Result<ArgError, Exit>> {
        seen.push(ai);
        let a = &self.actions[ai];
        let check = |v: &str| -> Result<(), Result<ArgError, Exit>> {
            if let Some(ch) = a.choices {
                if !ch.contains(&v) {
                    return Err(Ok(ArgError(format!(
                        "argument {}: invalid choice: {} (choose from {})",
                        a.name(),
                        py::repr_str(v),
                        ch.join(", ")
                    ))));
                }
            }
            Ok(())
        };
        match a.kind {
            Kind::Help => {
                print!("{}", self.help);
                return Err(Err(Exit::Code(0)));
            }
            Kind::StoreTrue => {
                ns.flags.insert(a.dest, true);
            }
            Kind::Store | Kind::Positional => {
                let v = args.into_iter().next().unwrap_or_default();
                check(&v)?;
                ns.values.insert(a.dest, Some(v));
            }
            Kind::Parser => {
                let name = args[0].clone();
                check(&name)?;
                ns.values.insert(a.dest, Some(name.clone()));
                let sub = parser_for(&name);
                let (subns, extras) = sub.parse_known_args(&args[1..]).map_err(Err)?;
                ns.values.extend(subns.values);
                ns.flags.extend(subns.flags);
                ns.unrecognized.extend(extras);
            }
        }
        Ok(())
    }

    fn parse_inner(&self, args: &[String]) -> Result<(Ns, Vec<String>), Result<ArgError, Exit>> {
        let mut ns = Ns::default();
        for a in &self.actions {
            match a.kind {
                Kind::StoreTrue => {
                    ns.flags.insert(a.dest, false);
                }
                Kind::Store if a.dest == "expiry" => {
                    ns.values.insert(a.dest, Some("90".into()));
                }
                Kind::Store => {
                    ns.values.insert(a.dest, None);
                }
                _ => {}
            }
        }
        // classify: 'O' option, 'A' argument, '-' for "--"
        let mut opt_idx: HashMap<usize, Vec<OptTuple>> = HashMap::new();
        let mut pattern = String::new();
        let mut after_dd = false;
        for (i, a) in args.iter().enumerate() {
            if after_dd {
                pattern.push('A');
            } else if a == "--" {
                pattern.push('-');
                after_dd = true;
            } else {
                match self.parse_optional(a) {
                    None => pattern.push('A'),
                    Some(t) => {
                        opt_idx.insert(i, t);
                        pattern.push('O');
                    }
                }
            }
        }
        let mut seen: Vec<usize> = Vec::new();
        let mut extras: Vec<String> = Vec::new();
        let mut positionals: Vec<usize> =
            (0..self.actions.len()).filter(|&i| matches!(self.actions[i].kind, Kind::Positional | Kind::Parser)).collect();

        let consume_positionals = |start: usize, positionals: &mut Vec<usize>, ns: &mut Ns, seen: &mut Vec<usize>| -> Result<usize, Result<ArgError, Exit>> {
            let counts = self.match_partial(positionals, &pattern[start..]);
            let mut idx = start;
            for (&ai, &n) in positionals.iter().zip(counts.iter()) {
                let mut vals: Vec<String> = args[idx..idx + n].to_vec();
                if self.actions[ai].kind == Kind::Parser {
                    if pattern.as_bytes()[idx] == b'-' {
                        vals.remove(0);
                    }
                } else if pattern[idx..idx + n].contains('-') {
                    if let Some(p) = vals.iter().position(|v| v == "--") {
                        vals.remove(p);
                    }
                }
                idx += n;
                self.take_action(ai, vals, ns, seen)?;
            }
            positionals.drain(..counts.len());
            Ok(idx)
        };

        let mut start = 0usize;
        let max_opt = opt_idx.keys().max().copied();
        while max_opt.is_some_and(|m| start <= m) {
            let next_opt = *opt_idx.keys().filter(|&&i| i >= start).min().expect("an option remains");
            if start != next_opt {
                let end = consume_positionals(start, &mut positionals, &mut ns, &mut seen)?;
                if end > start {
                    start = end;
                    continue;
                }
                start = end;
            }
            if !opt_idx.contains_key(&start) {
                extras.extend(args[start..next_opt].iter().cloned());
                start = next_opt;
            }
            start = self.consume_optional(start, args, &pattern, &opt_idx, &mut ns, &mut seen, &mut extras)?;
        }
        let stop = consume_positionals(start, &mut positionals, &mut ns, &mut seen)?;
        extras.extend(args[stop..].iter().cloned());

        let missing: Vec<String> = self
            .actions
            .iter()
            .enumerate()
            .filter(|(i, a)| matches!(a.kind, Kind::Positional | Kind::Parser) && !seen.contains(i))
            .map(|(_, a)| a.name())
            .collect();
        if !missing.is_empty() {
            return Err(Ok(ArgError(format!("the following arguments are required: {}", missing.join(", ")))));
        }
        Ok((ns, extras))
    }

    fn match_partial(&self, positionals: &[usize], pattern: &str) -> Vec<usize> {
        for i in (1..=positionals.len()).rev() {
            let re: String = positionals[..i].iter().map(|&a| self.actions[a].nargs_pattern()).collect();
            let re = regex::Regex::new(&format!("^{re}")).expect("nargs regex");
            if let Some(c) = re.captures(pattern) {
                let mut result: Vec<usize> = (1..c.len()).map(|g| c.get(g).map(|m| m.len()).unwrap_or(0)).collect();
                let end = c.get(0).expect("match").end();
                if end < pattern.len() && pattern.as_bytes()[end] == b'O' {
                    while result.last() == Some(&0) {
                        result.pop();
                    }
                }
                return result;
            }
        }
        Vec::new()
    }

    #[allow(clippy::too_many_arguments)]
    fn consume_optional(
        &self,
        start: usize,
        args: &[String],
        pattern: &str,
        opt_idx: &HashMap<usize, Vec<OptTuple>>,
        ns: &mut Ns,
        seen: &mut Vec<usize>,
        extras: &mut Vec<String>,
    ) -> Result<usize, Result<ArgError, Exit>> {
        let tuples = &opt_idx[&start];
        if tuples.len() > 1 {
            let opts: Vec<&str> = tuples.iter().map(|t| t.1.as_str()).collect();
            return Err(Ok(ArgError(format!("ambiguous option: {} could match {}", args[start], opts.join(", ")))));
        }
        let (mut action, mut option_string, mut sep, mut explicit) = tuples[0].clone();
        let mut todo: Vec<(usize, Vec<String>)> = Vec::new();
        let stop;
        loop {
            let Some(ai) = action else {
                extras.push(args[start].clone());
                return Ok(start + 1);
            };
            let a = &self.actions[ai];
            let takes = a.kind == Kind::Store;
            if let Some(ex) = explicit.clone() {
                let count = usize::from(takes);
                let second = option_string.chars().nth(1);
                if count == 0 && second != Some('-') && !ex.is_empty() {
                    if sep.as_deref().is_some_and(|s| !s.is_empty()) || ex.starts_with('-') {
                        return Err(Ok(ArgError(format!("argument {}: ignored explicit argument {}", a.name(), py::repr_str(&ex)))));
                    }
                    todo.push((ai, vec![]));
                    let first: String = ex.chars().take(1).collect();
                    option_string = format!("-{first}");
                    match self.lookup(&option_string) {
                        Some(next) => {
                            action = Some(next);
                            let rest: String = ex.chars().skip(1).collect();
                            if rest.is_empty() {
                                sep = None;
                                explicit = None;
                            } else if let Some(r) = rest.strip_prefix('=') {
                                sep = Some("=".into());
                                explicit = Some(r.to_string());
                            } else {
                                sep = Some(String::new());
                                explicit = Some(rest);
                            }
                        }
                        None => {
                            extras.push(format!("-{ex}"));
                            stop = start + 1;
                            break;
                        }
                    }
                } else if count == 1 {
                    stop = start + 1;
                    todo.push((ai, vec![ex]));
                    break;
                } else {
                    return Err(Ok(ArgError(format!("argument {}: ignored explicit argument {}", a.name(), py::repr_str(&ex)))));
                }
            } else {
                let next = start + 1;
                let count = if takes {
                    if pattern.as_bytes().get(next) == Some(&b'A') {
                        1
                    } else {
                        return Err(Ok(ArgError(format!("argument {}: expected one argument", a.name()))));
                    }
                } else {
                    0
                };
                stop = next + count;
                todo.push((ai, args[next..stop].to_vec()));
                break;
            }
        }
        for (ai, vals) in todo {
            self.take_action(ai, vals, ns, seen)?;
        }
        Ok(stop)
    }
}

/// parse_args() on the main parser: Ok(namespace) or the exit code after printing help or an error.
fn parse_args(args: &[String]) -> Result<Ns, Exit> {
    let main = parser_for("");
    let (ns, mut extras) = main.parse_known_args(args)?;
    extras.extend(ns.unrecognized.iter().cloned());
    if !extras.is_empty() {
        eprint!("{}", main.usage);
        eprintln!("{}: error: unrecognized arguments: {}", main.prog, extras.join(" "));
        return Err(Exit::Code(2));
    }
    Ok(ns)
}

// ------------------------------------------------------------------------------------------ commands
/// time.strftime("%Y-%m-%d %H:%M", time.localtime(t)) if t else "-"
fn when(t: &PyVal) -> String {
    if !t.truthy() {
        return "-".into();
    }
    let secs = match t {
        PyVal::Int(s) => s.parse::<i64>().unwrap_or(0),
        PyVal::Float(f) => f.floor() as i64,
        _ => 0,
    };
    use chrono::TimeZone;
    match chrono::Local.timestamp_opt(secs, 0).earliest() {
        Some(d) => d.format("%Y-%m-%d %H:%M").to_string(),
        None => "-".into(),
    }
}

fn s(v: Option<&PyVal>) -> String {
    match v {
        Some(PyVal::Str(x)) => x.s.clone(),
        Some(other) => other.repr(),
        None => String::new(),
    }
}

/// f"{value[:n]:n}" for a str: truncate and left-align by code points.
fn col(v: &str, n: usize) -> String {
    let t: String = v.chars().take(n).collect();
    format!("{t:<n$}")
}

struct Die(String);

impl<E: std::fmt::Display> From<E> for Die {
    fn from(e: E) -> Self {
        Die(format!("Traceback (most recent call last):\n{e}"))
    }
}

fn user_or_die(st: &Store, email: &str) -> Result<store::Row, Die> {
    match st.webui_user_by_email(email)? {
        Some(u) => Ok(u),
        None => Err(Die(format!("no Open WebUI user with email {}", py::repr_str(email)))),
    }
}

fn run(ns: &Ns) -> Result<(), Die> {
    let st = Store::from_env()?;
    st.init()?;
    let val = |k: &str| ns.values.get(k).cloned().flatten().unwrap_or_default();
    match val("cmd").as_str() {
        "list" => {
            let user = val("user");
            let uid = if user.is_empty() { None } else { Some(user_or_die(&st, &user)?.text("id")?) };
            let keys = st.list_keys(uid.as_deref(), ns.flags.get("all").copied().unwrap_or(false))?;
            let mut users: HashMap<String, String> = HashMap::new();
            println!(
                "{:8}  {:28}  {:20}  {:8}  {:16}  {:16}  {:16}  USES",
                "ID", "OWNER", "NAME", "STATUS", "CREATED", "EXPIRES", "LAST USED"
            );
            for k in &keys {
                let owner_id = s(k.get("user_id"));
                if !users.contains_key(&owner_id) {
                    let label = match st.webui_user(&owner_id)? {
                        Some(u) => u.text("email")?,
                        None => "(deleted user)".into(),
                    };
                    users.insert(owner_id.clone(), label);
                }
                let exp = k.get("expires_at").cloned().unwrap_or(PyVal::None);
                let expires = if exp.truthy() { when(&exp) } else { "never".into() };
                println!(
                    "{}  {}  {}  {}  {}  {}  {}  {}",
                    col(&s(k.get("id")), 8),
                    col(&users[&owner_id], 28),
                    col(&s(k.get("name")), 20),
                    col(&s(k.get("status")), 8),
                    col(&when(k.get("created_at").unwrap_or(&PyVal::None)), 16),
                    col(&expires, 16),
                    col(&when(k.get("last_used").unwrap_or(&PyVal::None)), 16),
                    s(k.get("uses")),
                );
            }
            if keys.is_empty() {
                println!("(none)");
            }
        }
        "create" => {
            let u = user_or_die(&st, &val("email"))?;
            let email = u.text("email")?;
            match st.create(&u.text("id")?, &PyStr::new(val("name")), &PyStr::new(val("expiry")))? {
                Created::Invalid(msg) => return Err(Die(msg)),
                Created::Ok { key, row } => {
                    let exp = row.get("expires_at").cloned().unwrap_or(PyVal::None);
                    let expires = if exp.truthy() { when(&exp) } else { "never".into() };
                    println!("Created key {} \"{}\" for {email} (expires {expires}).", s(row.get("id")), s(row.get("name")));
                    println!("Give it to the user now; it is not stored and can't be shown again:\n");
                    println!("{key}");
                }
            }
        }
        "revoke" => {
            let key_id = val("key_id");
            let kid: String = if key_id.starts_with("llm_") { key_id.chars().skip(4).take(8).collect() } else { key_id };
            if st.revoke(&kid, "admin-cli", None)? {
                println!("revoked {kid}");
            } else {
                println!("no active key with id {}", py::repr_str(&kid));
            }
        }
        "revoke-user" => {
            let u = user_or_die(&st, &val("email"))?;
            let n = st.revoke_user(&u.text("id")?, "admin-cli")?;
            println!("revoked {n} key(s) for {}", u.text("email")?);
        }
        other => return Err(Die(format!("unknown command {other}"))),
    }
    Ok(())
}

pub fn main(args: &[OsString]) -> ExitCode {
    let args: Vec<String> = args.iter().map(|a| a.to_string_lossy().into_owned()).collect();
    let ns = match parse_args(&args) {
        Ok(ns) => ns,
        Err(Exit::Code(c)) => return ExitCode::from(c),
    };
    match run(&ns) {
        Ok(()) => ExitCode::SUCCESS,
        Err(Die(msg)) => {
            eprintln!("{msg}");
            ExitCode::from(1)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(a: &[&str]) -> Result<Ns, Exit> {
        parse_args(&a.iter().map(|s| s.to_string()).collect::<Vec<_>>())
    }

    #[test]
    fn argparse_rules() {
        let ns = parse(&["create", "a@b", "my key", "--exp=never"]).unwrap();
        assert_eq!(ns.values["expiry"].as_deref(), Some("never"));
        assert_eq!(ns.values["name"].as_deref(), Some("my key"));
        let ns = parse(&["list", "--al", "--u", "x@y"]).unwrap();
        assert!(ns.flags["all"]);
        assert_eq!(ns.values["user"].as_deref(), Some("x@y"));
        assert_eq!(parse(&["revoke", "--", "--"]).unwrap().values["key_id"].as_deref(), Some("--"));
        assert_eq!(parse(&["revoke", "-5"]).unwrap().values["key_id"].as_deref(), Some("-5"));
        assert_eq!(parse(&["--", "list"]).unwrap().values["cmd"].as_deref(), Some("list"));
        assert_eq!(parse(&["revoke", "a", "--"]).unwrap().values["key_id"].as_deref(), Some("a"));
        assert_eq!(parse(&["create", "a"]).unwrap_err(), Exit::Code(2));
        assert_eq!(parse(&["list", "--", "--all"]).unwrap_err(), Exit::Code(2));
        assert_eq!(parse(&["list", "--user", "--", "x"]).unwrap_err(), Exit::Code(2));
        assert_eq!(parse(&["bogus"]).unwrap_err(), Exit::Code(2));
        assert_eq!(parse(&[]).unwrap_err(), Exit::Code(2));
    }
}
