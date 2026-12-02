//! Relational Schema Catalog, Binary Row Encoding, Expression Evaluator, and SQL Executor.
use std::collections::HashMap;

use crate::error::{DbError, DbResult, Value};
use crate::mvcc::MvccStore;
use crate::sql_ast::{BinOp, ColType, ColumnDef, Expr, SelectItem, Statement};

#[derive(Clone, Debug)]
pub struct TableSchema {
    pub name: String,
    pub columns: Vec<ColumnDef>,
    pub pk_index: usize,
}

impl TableSchema {
    pub fn col_index(&self, col: &str) -> DbResult<usize> {
        self.columns
            .iter()
            .position(|c| c.name.eq_ignore_ascii_case(col))
            .ok_or_else(|| DbError::ColumnNotFound {
                table: self.name.clone(),
                column: col.to_string(),
            })
    }

    pub fn validate_row(&self, row: &[Value]) -> DbResult<()> {
        if row.len() != self.columns.len() {
            return Err(DbError::InvalidArgument(format!(
                "table '{}' expects {} columns, got {}",
                self.name,
                self.columns.len(),
                row.len()
            )));
        }
        for (c, v) in self.columns.iter().zip(row.iter()) {
            if matches!(v, Value::Null) {
                if c.primary_key {
                    return Err(DbError::ConstraintViolation(format!(
                        "primary key column '{}' cannot be NULL",
                        c.name
                    )));
                }
                continue;
            }
            let ok = match (&c.col_type, v) {
                (ColType::Int, Value::Int(_)) => true,
                (ColType::Float, Value::Float(_)) | (ColType::Float, Value::Int(_)) => true,
                (ColType::Text, Value::Text(_)) => true,
                (ColType::Bool, Value::Bool(_)) => true,
                _ => false,
            };
            if !ok {
                return Err(DbError::TypeMismatch {
                    expected: format!("{:?}", c.col_type),
                    got: v.type_name().to_string(),
                });
            }
        }
        Ok(())
    }

    pub fn encode_schema(&self) -> Vec<u8> {
        let mut out = Vec::new();
        let nb = self.name.as_bytes();
        out.extend_from_slice(&(nb.len() as u32).to_le_bytes());
        out.extend_from_slice(nb);
        out.extend_from_slice(&(self.columns.len() as u32).to_le_bytes());
        for c in &self.columns {
            let cb = c.name.as_bytes();
            out.extend_from_slice(&(cb.len() as u32).to_le_bytes());
            out.extend_from_slice(cb);
            out.push(match c.col_type {
                ColType::Int => 1,
                ColType::Float => 2,
                ColType::Text => 3,
                ColType::Bool => 4,
            });
            out.push(if c.primary_key { 1 } else { 0 });
        }
        out
    }

    pub fn decode_schema(buf: &[u8]) -> DbResult<Self> {
        let mut cur = 0usize;
        let read_str = |c: &mut usize| -> DbResult<String> {
            if *c + 4 > buf.len() {
                return Err(DbError::CorruptWal { offset: *c, reason: "schema str len".into() });
            }
            let mut lb = [0u8; 4];
            lb.copy_from_slice(&buf[*c..*c + 4]);
            *c += 4;
            let n = u32::from_le_bytes(lb) as usize;
            if *c + n > buf.len() {
                return Err(DbError::CorruptWal { offset: *c, reason: "schema str body".into() });
            }
            let s = String::from_utf8(buf[*c..*c + n].to_vec())
                .map_err(|_| DbError::CorruptWal { offset: *c, reason: "schema utf8".into() })?;
            *c += n;
            Ok(s)
        };
        let name = read_str(&mut cur)?;
        if cur + 4 > buf.len() {
            return Err(DbError::CorruptWal { offset: cur, reason: "schema col count".into() });
        }
        let mut cb = [0u8; 4];
        cb.copy_from_slice(&buf[cur..cur + 4]);
        cur += 4;
        let ncols = u32::from_le_bytes(cb) as usize;
        let mut columns = Vec::with_capacity(ncols);
        for _ in 0..ncols {
            let cname = read_str(&mut cur)?;
            if cur + 2 > buf.len() {
                return Err(DbError::CorruptWal { offset: cur, reason: "schema col meta".into() });
            }
            let col_type = match buf[cur] {
                1 => ColType::Int,
                2 => ColType::Float,
                3 => ColType::Text,
                4 => ColType::Bool,
                x => return Err(DbError::CorruptWal { offset: cur, reason: format!("bad col type {}", x) }),
            };
            let primary_key = buf[cur + 1] != 0;
            cur += 2;
            columns.push(ColumnDef { name: cname, col_type, primary_key });
        }
        let pk_index = columns.iter().position(|c| c.primary_key).unwrap_or(0);
        Ok(TableSchema { name, columns, pk_index })
    }
}

pub fn encode_row(vals: &[Value]) -> Vec<u8> {
    let mut out = Vec::with_capacity(64);
    out.extend_from_slice(&(vals.len() as u32).to_le_bytes());
    for v in vals {
        v.encode_bytes(&mut out);
    }
    out
}

pub fn decode_row(buf: &[u8]) -> DbResult<Vec<Value>> {
    if buf.len() < 4 {
        return Err(DbError::CorruptWal { offset: 0, reason: "truncated row header".into() });
    }
    let mut nb = [0u8; 4];
    nb.copy_from_slice(&buf[0..4]);
    let n = u32::from_le_bytes(nb) as usize;
    let mut cur = 4usize;
    let mut vals = Vec::with_capacity(n);
    for _ in 0..n {
        vals.push(Value::decode_bytes(buf, &mut cur)?);
    }
    Ok(vals)
}

#[derive(Clone, Debug, PartialEq)]
pub enum ExecResult {
    Ok(String),
    RowsAffected(usize),
    QueryResult {
        columns: Vec<String>,
        rows: Vec<Vec<Value>>,
    },
}

pub fn eval_expr(expr: &Expr, schema: &TableSchema, row: &[Value]) -> DbResult<Value> {
    match expr {
        Expr::Literal(v) => Ok(v.clone()),
        Expr::Column(name) => {
            let idx = schema.col_index(name)?;
            Ok(row[idx].clone())
        }
        Expr::IsNull(inner) => {
            let v = eval_expr(inner, schema, row)?;
            Ok(Value::Bool(matches!(v, Value::Null)))
        }
        Expr::Not(inner) => match eval_expr(inner, schema, row)? {
            Value::Bool(b) => Ok(Value::Bool(!b)),
            other => Err(DbError::TypeMismatch { expected: "BOOL".into(), got: other.type_name().into() }),
        },
        Expr::Binary { left, op, right } => {
            let lv = eval_expr(left, schema, row)?;
            let rv = eval_expr(right, schema, row)?;
            match op {
                BinOp::Eq => Ok(Value::Bool(lv == rv)),
                BinOp::Neq => Ok(Value::Bool(lv != rv)),
                BinOp::Lt => Ok(Value::Bool(lv < rv)),
                BinOp::Le => Ok(Value::Bool(lv <= rv)),
                BinOp::Gt => Ok(Value::Bool(lv > rv)),
                BinOp::Ge => Ok(Value::Bool(lv >= rv)),
                BinOp::And => match (lv, rv) {
                    (Value::Bool(a), Value::Bool(b)) => Ok(Value::Bool(a && b)),
                    (a, b) => Err(DbError::TypeMismatch { expected: "BOOL".into(), got: format!("{},{}", a.type_name(), b.type_name()) }),
                },
                BinOp::Or => match (lv, rv) {
                    (Value::Bool(a), Value::Bool(b)) => Ok(Value::Bool(a || b)),
                    (a, b) => Err(DbError::TypeMismatch { expected: "BOOL".into(), got: format!("{},{}", a.type_name(), b.type_name()) }),
                },
                BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div => eval_arith(&lv, op, &rv),
            }
        }
    }
}

fn eval_arith(lv: &Value, op: &BinOp, rv: &Value) -> DbResult<Value> {
    match (lv, rv) {
        (Value::Int(a), Value::Int(b)) => match op {
            BinOp::Add => Ok(Value::Int(a.saturating_add(*b))),
            BinOp::Sub => Ok(Value::Int(a.saturating_sub(*b))),
            BinOp::Mul => Ok(Value::Int(a.saturating_mul(*b))),
            BinOp::Div => {
                if *b == 0 {
                    Err(DbError::InvalidArgument("division by zero".into()))
                } else {
                    Ok(Value::Int(a / b))
                }
            }
            _ => unreachable!(),
        },
        _ => {
            let a = lv.as_f64().ok_or_else(|| DbError::TypeMismatch { expected: "NUMBER".into(), got: lv.type_name().into() })?;
            let b = rv.as_f64().ok_or_else(|| DbError::TypeMismatch { expected: "NUMBER".into(), got: rv.type_name().into() })?;
            match op {
                BinOp::Add => Ok(Value::Float(a + b)),
                BinOp::Sub => Ok(Value::Float(a - b)),
                BinOp::Mul => Ok(Value::Float(a * b)),
                BinOp::Div => {
                    if b == 0.0 {
                        Err(DbError::InvalidArgument("division by zero".into()))
                    } else {
                        Ok(Value::Float(a / b))
                    }
                }
                _ => unreachable!(),
            }
        }
    }
}

fn row_key_bytes(table: &str, pk_val: &Value) -> Vec<u8> {
    let mut k = format!("row:{}:", table.to_ascii_lowercase()).into_bytes();
    match pk_val {
        Value::Int(v) => {
            // Order-preserving sign-flipped big-endian encoding!
            let ordered = (*v as u64) ^ (1u64 << 63);
            k.extend_from_slice(&ordered.to_be_bytes());
        }
        other => other.encode_bytes(&mut k),
    }
    k
}

fn schema_key_bytes(table: &str) -> Vec<u8> {
    format!("__schema__:{}", table.to_ascii_lowercase()).into_bytes()
}

pub fn load_catalog(store: &mut MvccStore) -> DbResult<HashMap<String, TableSchema>> {
    let tid = store.begin()?;
    let entries = store.scan_prefix(tid, b"__schema__:")?;
    store.rollback(tid)?;
    let mut cat = HashMap::new();
    for (_, raw) in entries {
        let s = TableSchema::decode_schema(&raw)?;
        cat.insert(s.name.to_ascii_lowercase(), s);
    }
    Ok(cat)
}

pub fn execute_statement(
    store: &mut MvccStore,
    catalog: &mut HashMap<String, TableSchema>,
    txn_id: u64,
    stmt: Statement,
) -> DbResult<ExecResult> {
    match stmt {
        Statement::Begin | Statement::Commit | Statement::Rollback => {
            Err(DbError::Internal("transaction control handled at Engine layer".into()))
        }
        Statement::CreateTable { table, columns } => {
            let key_low = table.to_ascii_lowercase();
            if catalog.contains_key(&key_low) {
                return Err(DbError::TableAlreadyExists(table));
            }
            if columns.is_empty() {
                return Err(DbError::InvalidArgument("table must have at least one column".into()));
            }
            let pk_index = columns.iter().position(|c| c.primary_key).unwrap_or(0);
            let schema = TableSchema { name: table.clone(), columns, pk_index };
            store.put(txn_id, schema_key_bytes(&table), schema.encode_schema())?;
            catalog.insert(key_low, schema);
            Ok(ExecResult::Ok(format!("CREATED TABLE {}", table)))
        }
        Statement::Insert { table, columns, values } => {
            let schema = catalog
                .get(&table.to_ascii_lowercase())
                .ok_or_else(|| DbError::TableNotFound(table.clone()))?
                .clone();
            let mut inserted = 0usize;
            for vals in values {
                let row = if let Some(ref cols) = columns {
                    if cols.len() != vals.len() {
                        return Err(DbError::InvalidArgument("column/value length mismatch".into()));
                    }
                    let mut full = vec![Value::Null; schema.columns.len()];
                    for (cn, v) in cols.iter().zip(vals.into_iter()) {
                        let ci = schema.col_index(cn)?;
                        full[ci] = v;
                    }
                    full
                } else {
                    vals
                };
                schema.validate_row(&row)?;
                let rk = row_key_bytes(&table, &row[schema.pk_index]);
                if store.get(txn_id, &rk)?.is_some() {
                    return Err(DbError::ConstraintViolation(format!(
                        "duplicate primary key {} in table '{}'",
                        row[schema.pk_index], table
                    )));
                }
                store.put(txn_id, rk, encode_row(&row))?;
                inserted += 1;
            }
            Ok(ExecResult::RowsAffected(inserted))
        }
        Statement::Select { table, items, filter, order_by, limit } => {
            let schema = catalog
                .get(&table.to_ascii_lowercase())
                .ok_or_else(|| DbError::TableNotFound(table.clone()))?
                .clone();
            let prefix = format!("row:{}:", table.to_ascii_lowercase()).into_bytes();
            let raw_rows = store.scan_prefix(txn_id, &prefix)?;
            let mut matched: Vec<Vec<Value>> = Vec::new();
            for (_, bytes) in raw_rows {
                let row = decode_row(&bytes)?;
                if let Some(ref expr) = filter {
                    match eval_expr(expr, &schema, &row)? {
                        Value::Bool(true) => matched.push(row),
                        Value::Bool(false) | Value::Null => {}
                        other => {
                            return Err(DbError::TypeMismatch {
                                expected: "BOOL".into(),
                                got: other.type_name().into(),
                            });
                        }
                    }
                } else {
                    matched.push(row);
                }
            }

            if let Some((ref col, asc)) = order_by {
                let oi = schema.col_index(col)?;
                matched.sort_by(|a, b| {
                    let ord = a[oi].cmp(&b[oi]);
                    if asc { ord } else { ord.reverse() }
                });
            }

            let is_agg = items.iter().any(|it| {
                matches!(it, SelectItem::CountStar | SelectItem::Sum(_) | SelectItem::Avg(_) | SelectItem::Min(_) | SelectItem::Max(_))
            });
            if is_agg {
                let mut cols = Vec::new();
                let mut agg_row = Vec::new();
                for it in &items {
                    match it {
                        SelectItem::CountStar => {
                            cols.push("COUNT(*)".to_string());
                            agg_row.push(Value::Int(matched.len() as i64));
                        }
                        SelectItem::Sum(c) => {
                            let ci = schema.col_index(c)?;
                            cols.push(format!("SUM({})", c));
                            let s: f64 = matched.iter().filter_map(|r| r[ci].as_f64()).sum();
                            if matched.iter().all(|r| matches!(r[ci], Value::Int(_) | Value::Null)) {
                                agg_row.push(Value::Int(s.round() as i64));
                            } else {
                                agg_row.push(Value::Float(s));
                            }
                        }
                        SelectItem::Avg(c) => {
                            let ci = schema.col_index(c)?;
                            cols.push(format!("AVG({})", c));
                            let vs: Vec<f64> = matched.iter().filter_map(|r| r[ci].as_f64()).collect();
                            if vs.is_empty() {
                                agg_row.push(Value::Null);
                            } else {
                                agg_row.push(Value::Float(vs.iter().sum::<f64>() / vs.len() as f64));
                            }
                        }
                        SelectItem::Min(c) => {
                            let ci = schema.col_index(c)?;
                            cols.push(format!("MIN({})", c));
                            let v = matched.iter().map(|r| r[ci].clone()).min().unwrap_or(Value::Null);
                            agg_row.push(v);
                        }
                        SelectItem::Max(c) => {
                            let ci = schema.col_index(c)?;
                            cols.push(format!("MAX({})", c));
                            let v = matched.iter().map(|r| r[ci].clone()).max().unwrap_or(Value::Null);
                            agg_row.push(v);
                        }
                        _ => return Err(DbError::InvalidArgument("cannot mix aggregate and non-aggregate items".into())),
                    }
                }
                return Ok(ExecResult::QueryResult { columns: cols, rows: vec![agg_row] });
            }

            if let Some(lim) = limit {
                matched.truncate(lim);
            }

            let mut out_cols = Vec::new();
            let mut proj_indices = Vec::new();
            for it in &items {
                match it {
                    SelectItem::Star => {
                        for (i, c) in schema.columns.iter().enumerate() {
                            out_cols.push(c.name.clone());
                            proj_indices.push(i);
                        }
                    }
                    SelectItem::Column(c) => {
                        let ci = schema.col_index(c)?;
                        out_cols.push(schema.columns[ci].name.clone());
                        proj_indices.push(ci);
                    }
                    _ => unreachable!(),
                }
            }
            let out_rows: Vec<Vec<Value>> = matched
                .into_iter()
                .map(|r| proj_indices.iter().map(|&i| r[i].clone()).collect())
                .collect();
            Ok(ExecResult::QueryResult { columns: out_cols, rows: out_rows })
        }
        Statement::Update { table, assignments, filter } => {
            let schema = catalog
                .get(&table.to_ascii_lowercase())
                .ok_or_else(|| DbError::TableNotFound(table.clone()))?
                .clone();
            let prefix = format!("row:{}:", table.to_ascii_lowercase()).into_bytes();
            let raw_rows = store.scan_prefix(txn_id, &prefix)?;
            let mut updated = 0usize;
            for (rk, bytes) in raw_rows {
                let mut row = decode_row(&bytes)?;
                let pass = if let Some(ref expr) = filter {
                    matches!(eval_expr(expr, &schema, &row)?, Value::Bool(true))
                } else {
                    true
                };
                if !pass {
                    continue;
                }
                let orig = row.clone();
                for (col, rhs) in &assignments {
                    let ci = schema.col_index(col)?;
                    row[ci] = eval_expr(rhs, &schema, &orig)?;
                }
                schema.validate_row(&row)?;
                let new_rk = row_key_bytes(&table, &row[schema.pk_index]);
                if new_rk != rk {
                    store.delete(txn_id, rk)?;
                }
                store.put(txn_id, new_rk, encode_row(&row))?;
                updated += 1;
            }
            Ok(ExecResult::RowsAffected(updated))
        }
        Statement::Delete { table, filter } => {
            let schema = catalog
                .get(&table.to_ascii_lowercase())
                .ok_or_else(|| DbError::TableNotFound(table.clone()))?
                .clone();
            let prefix = format!("row:{}:", table.to_ascii_lowercase()).into_bytes();
            let raw_rows = store.scan_prefix(txn_id, &prefix)?;
            let mut deleted = 0usize;
            for (rk, bytes) in raw_rows {
                let row = decode_row(&bytes)?;
                let pass = if let Some(ref expr) = filter {
                    matches!(eval_expr(expr, &schema, &row)?, Value::Bool(true))
                } else {
                    true
                };
                if pass {
                    store.delete(txn_id, rk)?;
                    deleted += 1;
                }
            }
            Ok(ExecResult::RowsAffected(deleted))
        }
    }
}
