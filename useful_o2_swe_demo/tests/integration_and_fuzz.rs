//! Exhaustive unit, integration, crash-recovery, MVCC conflict, and property-fuzz tests!
use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::PathBuf;

use useq_kvsql::btree::BTreeIndex;
use useq_kvsql::mvcc::MvccStore;
use useq_kvsql::{DbError, ExecResult, UseqDb, Value};

fn temp_wal(name: &str) -> PathBuf {
    let mut p = std::env::temp_dir();
    p.push(format!("useq_kvsql_{}_{}.wal", name, std::process::id()));
    let _ = fs::remove_file(&p);
    p
}

#[test]
fn test_btree_insert_range_delete_and_invariants() {
    let mut bt = BTreeIndex::new(3);
    let mut oracle = BTreeMap::new();
    let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next_rng = || -> u64 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };

    // 600 randomized insert / update / delete ops verified against std::collections::BTreeMap!
    for step in 0..600 {
        let k = (next_rng() % 180) as i64;
        let op = next_rng() % 3;
        if op == 0 || op == 1 {
            let v = format!("val_{}_{}", k, step);
            assert_eq!(bt.insert(k, v.clone()), oracle.insert(k, v));
        } else {
            assert_eq!(bt.remove(&k), oracle.remove(&k));
        }
        if step % 25 == 0 {
            bt.verify_invariants().expect("btree invariants must hold");
        }
    }
    bt.verify_invariants().expect("final btree invariants");
    assert_eq!(bt.len(), oracle.len());
    for (k, v) in &oracle {
        assert_eq!(bt.get(k), Some(v));
    }
    let got_range = bt.range(&30, &90);
    let exp_range: Vec<(i64, String)> = oracle.range(30..=90).map(|(&k, v)| (k, v.clone())).collect();
    assert_eq!(got_range, exp_range);
}

#[test]
fn test_mvcc_snapshot_isolation_and_write_conflict() {
    let wal = temp_wal("mvcc_iso");
    let mut store = MvccStore::open(&wal).unwrap();

    let t0 = store.begin().unwrap();
    store.put(t0, b"acct:alice".to_vec(), b"100".to_vec()).unwrap();
    store.commit(t0).unwrap();

    // Two concurrent transactions see the same snapshot!
    let t1 = store.begin().unwrap();
    let t2 = store.begin().unwrap();
    assert_eq!(store.get(t1, b"acct:alice").unwrap(), Some(b"100".to_vec()));
    assert_eq!(store.get(t2, b"acct:alice").unwrap(), Some(b"100".to_vec()));

    // t1 commits new balance; t2 still sees its isolated snapshot (100)!
    store.put(t1, b"acct:alice".to_vec(), b"150".to_vec()).unwrap();
    store.commit(t1).unwrap();
    assert_eq!(store.get(t2, b"acct:alice").unwrap(), Some(b"100".to_vec()));

    // t2 writing the same key must trigger First-Committer-Wins conflict!
    store.put(t2, b"acct:alice".to_vec(), b"200".to_vec()).unwrap();
    let err = store.commit(t2).unwrap_err();
    assert!(matches!(err, DbError::WriteConflict { .. }));
    assert_eq!(store.get_latest(b"acct:alice"), Some(b"150".to_vec()));
    let _ = fs::remove_file(&wal);
}

#[test]
fn test_wal_crash_recovery_and_torn_tail_tolerance() {
    let wal = temp_wal("wal_crash");
    {
        let mut store = MvccStore::open(&wal).unwrap();
        let t1 = store.begin().unwrap();
        store.put(t1, b"k1".to_vec(), b"committed_v1".to_vec()).unwrap();
        store.commit(t1).unwrap();

        // Uncommitted transaction left open when process "crashes"
        let t2 = store.begin().unwrap();
        store.put(t2, b"k1".to_vec(), b"dirty_uncommitted".to_vec()).unwrap();
        store.put(t2, b"k2".to_vec(), b"ghost".to_vec()).unwrap();
        // Deliberately drop without commit!
    }
    // Simulate a torn disk write (corrupted partial bytes appended at tail)
    {
        let mut f = OpenOptions::new().append(true).open(&wal).unwrap();
        f.write_all(&[0xFF, 0x00, 0x13, 0x37, 0xDE, 0xAD]).unwrap();
    }
    // Reopen and verify committed state survives intact while dirty + torn bytes are discarded!
    {
        let store = MvccStore::open(&wal).unwrap();
        assert_eq!(store.get_latest(b"k1"), Some(b"committed_v1".to_vec()));
        assert_eq!(store.get_latest(b"k2"), None);
        store.verify_btree_invariants().unwrap();
    }
    let _ = fs::remove_file(&wal);
}

#[test]
fn test_sql_end_to_end_crud_aggregates_transactions_and_recovery() {
    let wal = temp_wal("sql_e2e");
    {
        let mut db = UseqDb::open(&wal).unwrap();
        db.execute_sql("CREATE TABLE users (id INT PRIMARY KEY, name TEXT, score INT, active BOOL);")
            .unwrap();
        db.execute_sql(
            "INSERT INTO users VALUES (1, 'Ada', 98, TRUE), (2, 'Alan', 95, TRUE), (3, 'Grace', 99, FALSE), (4, 'Linus', 91, TRUE);",
        )
        .unwrap();

        // Filtered ORDER BY DESC LIMIT
        let res = db
            .execute_sql("SELECT name, score FROM users WHERE active = TRUE AND score >= 95 ORDER BY score DESC LIMIT 2;")
            .unwrap();
        assert_eq!(
            res,
            ExecResult::QueryResult {
                columns: vec!["name".into(), "score".into()],
                rows: vec![
                    vec![Value::Text("Ada".into()), Value::Int(98)],
                    vec![Value::Text("Alan".into()), Value::Int(95)],
                ],
            }
        );

        // Aggregates: COUNT(*), SUM, MIN, MAX
        let agg = db
            .execute_sql("SELECT COUNT(*), SUM(score), MIN(score), MAX(score) FROM users;")
            .unwrap();
        assert_eq!(
            agg,
            ExecResult::QueryResult {
                columns: vec!["COUNT(*)".into(), "SUM(score)".into(), "MIN(score)".into(), "MAX(score)".into()],
                rows: vec![vec![Value::Int(4), Value::Int(383), Value::Int(91), Value::Int(99)]],
            }
        );

        // Arithmetic UPDATE + ROLLBACK verification!
        db.execute_sql("BEGIN;").unwrap();
        db.execute_sql("UPDATE users SET score = score + 10 WHERE id = 4;").unwrap();
        db.execute_sql("DELETE FROM users WHERE id = 3;").unwrap();
        db.execute_sql("ROLLBACK;").unwrap();

        // Rollback must restore exact original values
        let after_rb = db.execute_sql("SELECT COUNT(*), SUM(score) FROM users;").unwrap();
        assert_eq!(
            after_rb,
            ExecResult::QueryResult {
                columns: vec!["COUNT(*)".into(), "SUM(score)".into()],
                rows: vec![vec![Value::Int(4), Value::Int(383)]],
            }
        );

        // Committed UPDATE survives reopen!
        db.execute_sql("BEGIN;").unwrap();
        db.execute_sql("UPDATE users SET score = score + 2 WHERE id = 2;").unwrap();
        db.execute_sql("COMMIT;").unwrap();
        let _ = db.gc();
    }

    // Reopen from WAL and verify catalog + rows recovered cleanly!
    {
        let mut db = UseqDb::open(&wal).unwrap();
        let res = db.execute_sql("SELECT score FROM users WHERE id = 2;").unwrap();
        assert_eq!(
            res,
            ExecResult::QueryResult {
                columns: vec!["score".into()],
                rows: vec![vec![Value::Int(97)]],
            }
        );
    }
    let _ = fs::remove_file(&wal);
}

#[test]
fn test_property_fuzz_transactional_sql_vs_reference_oracle() {
    let wal = temp_wal("sql_fuzz");
    let mut db = UseqDb::open(&wal).unwrap();
    db.execute_sql("CREATE TABLE items (id INT PRIMARY KEY, qty INT);").unwrap();
    let mut oracle: BTreeMap<i64, i64> = BTreeMap::new();
    let mut rng: u64 = 0xCAFE_BABE_1234_5678;
    let mut next_u = || -> u64 {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
        rng >> 32
    };

    for _ in 0..250 {
        let id = (next_u() % 40) as i64;
        let qty = (next_u() % 100) as i64;
        let act = next_u() % 4;
        match act {
            0 => {
                if !oracle.contains_key(&id) {
                    db.execute_sql(&format!("INSERT INTO items VALUES ({}, {});", id, qty)).unwrap();
                    oracle.insert(id, qty);
                }
            }
            1 => {
                let delta = (next_u() % 7) as i64;
                db.execute_sql(&format!("UPDATE items SET qty = qty + {} WHERE id = {};", delta, id)).unwrap();
                if let Some(v) = oracle.get_mut(&id) {
                    *v += delta;
                }
            }
            2 => {
                db.execute_sql(&format!("DELETE FROM items WHERE id = {};", id)).unwrap();
                oracle.remove(&id);
            }
            _ => {
                // Transactional rollback fuzz — must NEVER mutate oracle!
                db.execute_sql("BEGIN;").unwrap();
                db.execute_sql(&format!("UPDATE items SET qty = 99999 WHERE id = {};", id)).unwrap();
                db.execute_sql("ROLLBACK;").unwrap();
            }
        }
    }

    let res = db.execute_sql("SELECT id, qty FROM items ORDER BY id ASC;").unwrap();
    let exp_rows: Vec<Vec<Value>> = oracle.into_iter().map(|(k, v)| vec![Value::Int(k), Value::Int(v)]).collect();
    assert_eq!(
        res,
        ExecResult::QueryResult {
            columns: vec!["id".into(), "qty".into()],
            rows: exp_rows,
        }
    );
    db.store().verify_btree_invariants().unwrap();
    let _ = fs::remove_file(&wal);
}
