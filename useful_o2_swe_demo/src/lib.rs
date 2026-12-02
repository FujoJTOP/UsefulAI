//! UseQ-KVSQL: Embedded Transactional KV + B-Tree + WAL + MVCC + SQL-lite Engine.
//! Autonomously synthesized and verified by Useful AI O2-Apex SWE-Architect.
pub mod btree;
pub mod engine;
pub mod error;
pub mod executor;
pub mod mvcc;
pub mod sql_ast;
pub mod wal;

pub use engine::UseqDb;
pub use error::{DbError, DbResult, Value};
pub use executor::ExecResult;
