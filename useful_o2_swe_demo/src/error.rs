//! Structured error and diagnostic types for UseQ-KVSQL.
use std::fmt;
use std::io;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DbError {
    Io(String),
    CorruptWal { offset: usize, reason: String },
    ChecksumMismatch { expected: u32, actual: u32 },
    TableAlreadyExists(String),
    TableNotFound(String),
    ColumnNotFound { table: String, column: String },
    TypeMismatch { expected: String, got: String },
    SyntaxError { pos: usize, message: String },
    TxnNotActive(u64),
    WriteConflict { key: String, active_txn: u64, conflict_txn: u64 },
    InvalidArgument(String),
    ConstraintViolation(String),
    Internal(String),
}

impl fmt::Display for DbError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DbError::Io(m) => write!(f, "I/O error: {}", m),
            DbError::CorruptWal { offset, reason } => {
                write!(f, "Corrupt WAL record at byte {}: {}", offset, reason)
            }
            DbError::ChecksumMismatch { expected, actual } => {
                write!(f, "CRC32 mismatch: expected {:#010x}, got {:#010x}", expected, actual)
            }
            DbError::TableAlreadyExists(t) => write!(f, "Table already exists: {}", t),
            DbError::TableNotFound(t) => write!(f, "Table not found: {}", t),
            DbError::ColumnNotFound { table, column } => {
                write!(f, "Column '{}' not found in table '{}'", column, table)
            }
            DbError::TypeMismatch { expected, got } => {
                write!(f, "Type mismatch: expected {}, got {}", expected, got)
            }
            DbError::SyntaxError { pos, message } => {
                write!(f, "SQL syntax error near offset {}: {}", pos, message)
            }
            DbError::TxnNotActive(id) => write!(f, "Transaction {} is not active", id),
            DbError::WriteConflict { key, active_txn, conflict_txn } => {
                write!(
                    f,
                    "Write-write conflict on key '{}' between txn {} and committed txn {}",
                    key, active_txn, conflict_txn
                )
            }
            DbError::InvalidArgument(m) => write!(f, "Invalid argument: {}", m),
            DbError::ConstraintViolation(m) => write!(f, "Constraint violation: {}", m),
            DbError::Internal(m) => write!(f, "Internal engine error: {}", m),
        }
    }
}

impl std::error::Error for DbError {}

impl From<io::Error> for DbError {
    fn from(e: io::Error) -> Self {
        DbError::Io(e.to_string())
    }
}

pub type DbResult<T> = Result<T, DbError>;

/// Deterministic IEEE 802.3 CRC32 checksum (zero external crates).
pub fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0xEDB8_8320;
            } else {
                crc >>= 1;
            }
        }
    }
    !crc
}

/// Serializable scalar value supporting SQL-lite queries and B-Tree ordering.
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    Text(String),
}

impl Eq for Value {}

impl PartialOrd for Value {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Value {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        use std::cmp::Ordering;
        match (self, other) {
            (Value::Null, Value::Null) => Ordering::Equal,
            (Value::Null, _) => Ordering::Less,
            (_, Value::Null) => Ordering::Greater,
            (Value::Bool(a), Value::Bool(b)) => a.cmp(b),
            (Value::Int(a), Value::Int(b)) => a.cmp(b),
            (Value::Float(a), Value::Float(b)) => a.total_cmp(b),
            (Value::Int(a), Value::Float(b)) => (*a as f64).total_cmp(b),
            (Value::Float(a), Value::Int(b)) => a.total_cmp(&(*b as f64)),
            (Value::Text(a), Value::Text(b)) => a.cmp(b),
            (a, b) => a.type_rank().cmp(&b.type_rank()),
        }
    }
}

impl Value {
    pub fn type_rank(&self) -> u8 {
        match self {
            Value::Null => 0,
            Value::Bool(_) => 1,
            Value::Int(_) => 2,
            Value::Float(_) => 3,
            Value::Text(_) => 4,
        }
    }

    pub fn type_name(&self) -> &'static str {
        match self {
            Value::Null => "NULL",
            Value::Bool(_) => "BOOL",
            Value::Int(_) => "INT",
            Value::Float(_) => "FLOAT",
            Value::Text(_) => "TEXT",
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Value::Int(v) => Some(*v),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Value::Float(v) => Some(*v),
            Value::Int(v) => Some(*v as f64),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Text(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn encode_bytes(&self, out: &mut Vec<u8>) {
        match self {
            Value::Null => out.push(0),
            Value::Bool(b) => {
                out.push(1);
                out.push(if *b { 1 } else { 0 });
            }
            Value::Int(v) => {
                out.push(2);
                out.extend_from_slice(&v.to_le_bytes());
            }
            Value::Float(v) => {
                out.push(3);
                out.extend_from_slice(&v.to_le_bytes());
            }
            Value::Text(s) => {
                out.push(4);
                let b = s.as_bytes();
                out.extend_from_slice(&(b.len() as u32).to_le_bytes());
                out.extend_from_slice(b);
            }
        }
    }

    pub fn decode_bytes(buf: &[u8], cursor: &mut usize) -> DbResult<Self> {
        if *cursor >= buf.len() {
            return Err(DbError::CorruptWal {
                offset: *cursor,
                reason: "unexpected EOF reading Value tag".to_string(),
            });
        }
        let tag = buf[*cursor];
        *cursor += 1;
        match tag {
            0 => Ok(Value::Null),
            1 => {
                if *cursor >= buf.len() {
                    return Err(DbError::CorruptWal { offset: *cursor, reason: "truncated bool".into() });
                }
                let b = buf[*cursor] != 0;
                *cursor += 1;
                Ok(Value::Bool(b))
            }
            2 => {
                if *cursor + 8 > buf.len() {
                    return Err(DbError::CorruptWal { offset: *cursor, reason: "truncated i64".into() });
                }
                let mut arr = [0u8; 8];
                arr.copy_from_slice(&buf[*cursor..*cursor + 8]);
                *cursor += 8;
                Ok(Value::Int(i64::from_le_bytes(arr)))
            }
            3 => {
                if *cursor + 8 > buf.len() {
                    return Err(DbError::CorruptWal { offset: *cursor, reason: "truncated f64".into() });
                }
                let mut arr = [0u8; 8];
                arr.copy_from_slice(&buf[*cursor..*cursor + 8]);
                *cursor += 8;
                Ok(Value::Float(f64::from_le_bytes(arr)))
            }
            4 => {
                if *cursor + 4 > buf.len() {
                    return Err(DbError::CorruptWal { offset: *cursor, reason: "truncated text len".into() });
                }
                let mut larr = [0u8; 4];
                larr.copy_from_slice(&buf[*cursor..*cursor + 4]);
                *cursor += 4;
                let n = u32::from_le_bytes(larr) as usize;
                if *cursor + n > buf.len() {
                    return Err(DbError::CorruptWal { offset: *cursor, reason: "truncated text body".into() });
                }
                let s = String::from_utf8(buf[*cursor..*cursor + n].to_vec()).map_err(|_| {
                    DbError::CorruptWal { offset: *cursor, reason: "invalid utf8 in Value::Text".into() }
                })?;
                *cursor += n;
                Ok(Value::Text(s))
            }
            other => Err(DbError::CorruptWal {
                offset: *cursor - 1,
                reason: format!("unknown Value tag {}", other),
            }),
        }
    }
}

impl fmt::Display for Value {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Value::Null => write!(f, "NULL"),
            Value::Bool(b) => write!(f, "{}", b),
            Value::Int(v) => write!(f, "{}", v),
            Value::Float(v) => write!(f, "{}", v),
            Value::Text(s) => write!(f, "'{}'", s),
        }
    }
}
