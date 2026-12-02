//! High-level embedded transactional SQL & KV Engine (`UseqDb`).
use std::collections::HashMap;
use std::path::Path;

use crate::error::DbResult;
use crate::executor::{execute_statement, load_catalog, ExecResult, TableSchema};
use crate::mvcc::MvccStore;
use crate::sql_ast::{Parser, Statement};

pub struct UseqDb {
    store: MvccStore,
    catalog: HashMap<String, TableSchema>,
    active_session_txn: Option<u64>,
}

impl UseqDb {
    pub fn open(wal_path: &Path) -> DbResult<Self> {
        let mut store = MvccStore::open(wal_path)?;
        let catalog = load_catalog(&mut store)?;
        Ok(UseqDb {
            store,
            catalog,
            active_session_txn: None,
        })
    }

    pub fn execute_sql(&mut self, sql: &str) -> DbResult<ExecResult> {
        let stmt = Parser::parse_sql(sql)?;
        match stmt {
            Statement::Begin => {
                if let Some(tid) = self.active_session_txn {
                    return Ok(ExecResult::Ok(format!("TXN {} ALREADY ACTIVE", tid)));
                }
                let tid = self.store.begin()?;
                self.active_session_txn = Some(tid);
                Ok(ExecResult::Ok(format!("BEGIN {}", tid)))
            }
            Statement::Commit => {
                if let Some(tid) = self.active_session_txn.take() {
                    let ts = self.store.commit(tid)?;
                    Ok(ExecResult::Ok(format!("COMMIT ts={}", ts)))
                } else {
                    Ok(ExecResult::Ok("NO ACTIVE TXN".to_string()))
                }
            }
            Statement::Rollback => {
                if let Some(tid) = self.active_session_txn.take() {
                    self.store.rollback(tid)?;
                    self.catalog = load_catalog(&mut self.store)?;
                    Ok(ExecResult::Ok(format!("ROLLBACK {}", tid)))
                } else {
                    Ok(ExecResult::Ok("NO ACTIVE TXN".to_string()))
                }
            }
            other => {
                if let Some(tid) = self.active_session_txn {
                    execute_statement(&mut self.store, &mut self.catalog, tid, other)
                } else {
                    let tid = self.store.begin()?;
                    match execute_statement(&mut self.store, &mut self.catalog, tid, other) {
                        Ok(res) => {
                            self.store.commit(tid)?;
                            Ok(res)
                        }
                        Err(e) => {
                            let _ = self.store.rollback(tid);
                            self.catalog = load_catalog(&mut self.store)?;
                            Err(e)
                        }
                    }
                }
            }
        }
    }

    pub fn store_mut(&mut self) -> &mut MvccStore {
        &mut self.store
    }

    pub fn store(&self) -> &MvccStore {
        &self.store
    }

    pub fn gc(&mut self) -> usize {
        self.store.garbage_collect()
    }
}
