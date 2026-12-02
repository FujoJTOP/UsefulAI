//! Zero-dependency Lexer and Recursive-Descent SQL-lite Parser.
//! Supports: CREATE TABLE, INSERT INTO, SELECT ... FROM ... WHERE ... ORDER BY ... LIMIT,
//! UPDATE ... SET ... WHERE, DELETE FROM ... WHERE, BEGIN, COMMIT, ROLLBACK.
use crate::error::{DbError, DbResult, Value};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ColType {
    Int,
    Float,
    Text,
    Bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ColumnDef {
    pub name: String,
    pub col_type: ColType,
    pub primary_key: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BinOp {
    Eq,
    Neq,
    Lt,
    Le,
    Gt,
    Ge,
    And,
    Or,
    Add,
    Sub,
    Mul,
    Div,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Expr {
    Literal(Value),
    Column(String),
    Binary { left: Box<Expr>, op: BinOp, right: Box<Expr> },
    Not(Box<Expr>),
    IsNull(Box<Expr>),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SelectItem {
    Star,
    Column(String),
    CountStar,
    Sum(String),
    Avg(String),
    Min(String),
    Max(String),
}

#[derive(Clone, Debug, PartialEq)]
pub enum Statement {
    Begin,
    Commit,
    Rollback,
    CreateTable {
        table: String,
        columns: Vec<ColumnDef>,
    },
    Insert {
        table: String,
        columns: Option<Vec<String>>,
        values: Vec<Vec<Value>>,
    },
    Select {
        table: String,
        items: Vec<SelectItem>,
        filter: Option<Expr>,
        order_by: Option<(String, bool)>, // (col, ascending)
        limit: Option<usize>,
    },
    Update {
        table: String,
        assignments: Vec<(String, Expr)>,
        filter: Option<Expr>,
    },
    Delete {
        table: String,
        filter: Option<Expr>,
    },
}

#[derive(Clone, Debug, PartialEq)]
enum Tok {
    Ident(String),
    Int(i64),
    Float(f64),
    Str(String),
    LParen,
    RParen,
    Comma,
    Semi,
    Star,
    Eq,
    Neq,
    Lt,
    Le,
    Gt,
    Ge,
    Plus,
    Minus,
    Slash,
    Eof,
}

struct Lexer<'a> {
    src: &'a [u8],
    pos: usize,
}

impl<'a> Lexer<'a> {
    fn new(input: &'a str) -> Self {
        Lexer {
            src: input.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.src.len() {
            let b = self.src[self.pos];
            if b.is_ascii_whitespace() {
                self.pos += 1;
            } else if b == b'-' && self.pos + 1 < self.src.len() && self.src[self.pos + 1] == b'-' {
                while self.pos < self.src.len() && self.src[self.pos] != b'\n' {
                    self.pos += 1;
                }
            } else {
                break;
            }
        }
    }

    fn next_token(&mut self) -> DbResult<(usize, Tok)> {
        self.skip_ws();
        let start = self.pos;
        if self.pos >= self.src.len() {
            return Ok((start, Tok::Eof));
        }
        let b = self.src[self.pos];
        match b {
            b'(' => { self.pos += 1; Ok((start, Tok::LParen)) }
            b')' => { self.pos += 1; Ok((start, Tok::RParen)) }
            b',' => { self.pos += 1; Ok((start, Tok::Comma)) }
            b';' => { self.pos += 1; Ok((start, Tok::Semi)) }
            b'*' => { self.pos += 1; Ok((start, Tok::Star)) }
            b'+' => { self.pos += 1; Ok((start, Tok::Plus)) }
            b'/' => { self.pos += 1; Ok((start, Tok::Slash)) }
            b'=' => { self.pos += 1; Ok((start, Tok::Eq)) }
            b'!' => {
                if self.pos + 1 < self.src.len() && self.src[self.pos + 1] == b'=' {
                    self.pos += 2;
                    Ok((start, Tok::Neq))
                } else {
                    Err(DbError::SyntaxError { pos: start, message: "expected '!='".into() })
                }
            }
            b'<' => {
                if self.pos + 1 < self.src.len() && self.src[self.pos + 1] == b'=' {
                    self.pos += 2;
                    Ok((start, Tok::Le))
                } else if self.pos + 1 < self.src.len() && self.src[self.pos + 1] == b'>' {
                    self.pos += 2;
                    Ok((start, Tok::Neq))
                } else {
                    self.pos += 1;
                    Ok((start, Tok::Lt))
                }
            }
            b'>' => {
                if self.pos + 1 < self.src.len() && self.src[self.pos + 1] == b'=' {
                    self.pos += 2;
                    Ok((start, Tok::Ge))
                } else {
                    self.pos += 1;
                    Ok((start, Tok::Gt))
                }
            }
            b'\'' => {
                self.pos += 1;
                let mut s = String::new();
                while self.pos < self.src.len() {
                    let c = self.src[self.pos] as char;
                    self.pos += 1;
                    if c == '\'' {
                        if self.pos < self.src.len() && self.src[self.pos] == b'\'' {
                            s.push('\'');
                            self.pos += 1;
                        } else {
                            return Ok((start, Tok::Str(s)));
                        }
                    } else {
                        s.push(c);
                    }
                }
                Err(DbError::SyntaxError { pos: start, message: "unterminated string literal".into() })
            }
            b'-' => {
                if self.pos + 1 < self.src.len() && self.src[self.pos + 1].is_ascii_digit() {
                    self.lex_number(start)
                } else {
                    self.pos += 1;
                    Ok((start, Tok::Minus))
                }
            }
            c if c.is_ascii_digit() => self.lex_number(start),
            c if c.is_ascii_alphabetic() || c == b'_' => {
                while self.pos < self.src.len()
                    && (self.src[self.pos].is_ascii_alphanumeric() || self.src[self.pos] == b'_')
                {
                    self.pos += 1;
                }
                let s = std::str::from_utf8(&self.src[start..self.pos]).unwrap().to_string();
                Ok((start, Tok::Ident(s)))
            }
            other => Err(DbError::SyntaxError {
                pos: start,
                message: format!("unexpected byte '{}'", other as char),
            }),
        }
    }

    fn lex_number(&mut self, start: usize) -> DbResult<(usize, Tok)> {
        if self.src[self.pos] == b'-' {
            self.pos += 1;
        }
        let mut is_float = false;
        while self.pos < self.src.len() {
            let b = self.src[self.pos];
            if b.is_ascii_digit() {
                self.pos += 1;
            } else if b == b'.' && !is_float {
                is_float = true;
                self.pos += 1;
            } else {
                break;
            }
        }
        let raw = std::str::from_utf8(&self.src[start..self.pos]).unwrap();
        if is_float {
            let v = raw.parse::<f64>().map_err(|_| DbError::SyntaxError {
                pos: start,
                message: format!("invalid float literal '{}'", raw),
            })?;
            Ok((start, Tok::Float(v)))
        } else {
            let v = raw.parse::<i64>().map_err(|_| DbError::SyntaxError {
                pos: start,
                message: format!("invalid integer literal '{}'", raw),
            })?;
            Ok((start, Tok::Int(v)))
        }
    }
}

pub struct Parser {
    tokens: Vec<(usize, Tok)>,
    idx: usize,
}

impl Parser {
    pub fn parse_sql(sql: &str) -> DbResult<Statement> {
        let mut lex = Lexer::new(sql);
        let mut tokens = Vec::new();
        loop {
            let tk = lex.next_token()?;
            let is_eof = tk.1 == Tok::Eof;
            tokens.push(tk);
            if is_eof {
                break;
            }
        }
        let mut p = Parser { tokens, idx: 0 };
        let stmt = p.parse_stmt()?;
        if p.peek() == &Tok::Semi {
            p.advance();
        }
        if p.peek() != &Tok::Eof {
            return Err(DbError::SyntaxError {
                pos: p.cur_pos(),
                message: format!("unexpected trailing token {:?}", p.peek()),
            });
        }
        Ok(stmt)
    }

    fn peek(&self) -> &Tok {
        &self.tokens[self.idx.min(self.tokens.len() - 1)].1
    }

    fn cur_pos(&self) -> usize {
        self.tokens[self.idx.min(self.tokens.len() - 1)].0
    }

    fn advance(&mut self) -> Tok {
        let t = self.peek().clone();
        if self.idx + 1 < self.tokens.len() {
            self.idx += 1;
        }
        t
    }

    fn expect_kw(&mut self, kw: &str) -> DbResult<()> {
        match self.advance() {
            Tok::Ident(s) if s.eq_ignore_ascii_case(kw) => Ok(()),
            other => Err(DbError::SyntaxError {
                pos: self.cur_pos(),
                message: format!("expected keyword '{}', got {:?}", kw, other),
            }),
        }
    }

    fn match_kw(&mut self, kw: &str) -> bool {
        if let Tok::Ident(s) = self.peek() {
            if s.eq_ignore_ascii_case(kw) {
                self.advance();
                return true;
            }
        }
        false
    }

    fn expect_ident(&mut self) -> DbResult<String> {
        match self.advance() {
            Tok::Ident(s) => Ok(s),
            other => Err(DbError::SyntaxError {
                pos: self.cur_pos(),
                message: format!("expected identifier, got {:?}", other),
            }),
        }
    }

    fn expect_tok(&mut self, want: Tok) -> DbResult<()> {
        let got = self.advance();
        if got == want {
            Ok(())
        } else {
            Err(DbError::SyntaxError {
                pos: self.cur_pos(),
                message: format!("expected {:?}, got {:?}", want, got),
            })
        }
    }

    fn parse_stmt(&mut self) -> DbResult<Statement> {
        if self.match_kw("BEGIN") {
            return Ok(Statement::Begin);
        }
        if self.match_kw("COMMIT") {
            return Ok(Statement::Commit);
        }
        if self.match_kw("ROLLBACK") {
            return Ok(Statement::Rollback);
        }
        if self.match_kw("CREATE") {
            return self.parse_create_table();
        }
        if self.match_kw("INSERT") {
            return self.parse_insert();
        }
        if self.match_kw("SELECT") {
            return self.parse_select();
        }
        if self.match_kw("UPDATE") {
            return self.parse_update();
        }
        if self.match_kw("DELETE") {
            return self.parse_delete();
        }
        Err(DbError::SyntaxError {
            pos: self.cur_pos(),
            message: format!("unsupported statement start {:?}", self.peek()),
        })
    }

    fn parse_create_table(&mut self) -> DbResult<Statement> {
        self.expect_kw("TABLE")?;
        let table = self.expect_ident()?;
        self.expect_tok(Tok::LParen)?;
        let mut columns = Vec::new();
        loop {
            let name = self.expect_ident()?;
            let ty_name = self.expect_ident()?;
            let col_type = match ty_name.to_ascii_uppercase().as_str() {
                "INT" | "INTEGER" | "BIGINT" => ColType::Int,
                "FLOAT" | "DOUBLE" | "REAL" => ColType::Float,
                "TEXT" | "VARCHAR" | "STRING" => ColType::Text,
                "BOOL" | "BOOLEAN" => ColType::Bool,
                _ => {
                    return Err(DbError::SyntaxError {
                        pos: self.cur_pos(),
                        message: format!("unknown column type '{}'", ty_name),
                    });
                }
            };
            let mut primary_key = false;
            if self.match_kw("PRIMARY") {
                self.expect_kw("KEY")?;
                primary_key = true;
            }
            columns.push(ColumnDef { name, col_type, primary_key });
            if self.peek() == &Tok::Comma {
                self.advance();
            } else {
                break;
            }
        }
        self.expect_tok(Tok::RParen)?;
        Ok(Statement::CreateTable { table, columns })
    }

    fn parse_literal_val(&mut self) -> DbResult<Value> {
        match self.advance() {
            Tok::Int(v) => Ok(Value::Int(v)),
            Tok::Float(v) => Ok(Value::Float(v)),
            Tok::Str(s) => Ok(Value::Text(s)),
            Tok::Ident(s) if s.eq_ignore_ascii_case("TRUE") => Ok(Value::Bool(true)),
            Tok::Ident(s) if s.eq_ignore_ascii_case("FALSE") => Ok(Value::Bool(false)),
            Tok::Ident(s) if s.eq_ignore_ascii_case("NULL") => Ok(Value::Null),
            other => Err(DbError::SyntaxError {
                pos: self.cur_pos(),
                message: format!("expected literal value, got {:?}", other),
            }),
        }
    }

    fn parse_insert(&mut self) -> DbResult<Statement> {
        self.expect_kw("INTO")?;
        let table = self.expect_ident()?;
        let mut columns = None;
        if self.peek() == &Tok::LParen {
            self.advance();
            let mut cols = Vec::new();
            loop {
                cols.push(self.expect_ident()?);
                if self.peek() == &Tok::Comma {
                    self.advance();
                } else {
                    break;
                }
            }
            self.expect_tok(Tok::RParen)?;
            columns = Some(cols);
        }
        self.expect_kw("VALUES")?;
        let mut values = Vec::new();
        loop {
            self.expect_tok(Tok::LParen)?;
            let mut row = Vec::new();
            loop {
                row.push(self.parse_literal_val()?);
                if self.peek() == &Tok::Comma {
                    self.advance();
                } else {
                    break;
                }
            }
            self.expect_tok(Tok::RParen)?;
            values.push(row);
            if self.peek() == &Tok::Comma {
                self.advance();
            } else {
                break;
            }
        }
        Ok(Statement::Insert { table, columns, values })
    }

    fn parse_select(&mut self) -> DbResult<Statement> {
        let mut items = Vec::new();
        loop {
            if self.peek() == &Tok::Star {
                self.advance();
                items.push(SelectItem::Star);
            } else {
                let id = self.expect_ident()?;
                if self.peek() == &Tok::LParen {
                    self.advance();
                    let up = id.to_ascii_uppercase();
                    if up == "COUNT" && self.peek() == &Tok::Star {
                        self.advance();
                        self.expect_tok(Tok::RParen)?;
                        items.push(SelectItem::CountStar);
                    } else {
                        let col = self.expect_ident()?;
                        self.expect_tok(Tok::RParen)?;
                        match up.as_str() {
                            "SUM" => items.push(SelectItem::Sum(col)),
                            "AVG" => items.push(SelectItem::Avg(col)),
                            "MIN" => items.push(SelectItem::Min(col)),
                            "MAX" => items.push(SelectItem::Max(col)),
                            _ => {
                                return Err(DbError::SyntaxError {
                                    pos: self.cur_pos(),
                                    message: format!("unsupported aggregate '{}'", up),
                                });
                            }
                        }
                    }
                } else {
                    items.push(SelectItem::Column(id));
                }
            }
            if self.peek() == &Tok::Comma {
                self.advance();
            } else {
                break;
            }
        }
        self.expect_kw("FROM")?;
        let table = self.expect_ident()?;
        let filter = if self.match_kw("WHERE") {
            Some(self.parse_expr_or()?)
        } else {
            None
        };
        let order_by = if self.match_kw("ORDER") {
            self.expect_kw("BY")?;
            let col = self.expect_ident()?;
            let asc = if self.match_kw("DESC") {
                false
            } else {
                let _ = self.match_kw("ASC");
                true
            };
            Some((col, asc))
        } else {
            None
        };
        let limit = if self.match_kw("LIMIT") {
            match self.advance() {
                Tok::Int(n) if n >= 0 => Some(n as usize),
                other => {
                    return Err(DbError::SyntaxError {
                        pos: self.cur_pos(),
                        message: format!("invalid LIMIT {:?}", other),
                    });
                }
            }
        } else {
            None
        };
        Ok(Statement::Select { table, items, filter, order_by, limit })
    }

    fn parse_update(&mut self) -> DbResult<Statement> {
        let table = self.expect_ident()?;
        self.expect_kw("SET")?;
        let mut assignments = Vec::new();
        loop {
            let col = self.expect_ident()?;
            self.expect_tok(Tok::Eq)?;
            let expr = self.parse_expr_add()?;
            assignments.push((col, expr));
            if self.peek() == &Tok::Comma {
                self.advance();
            } else {
                break;
            }
        }
        let filter = if self.match_kw("WHERE") {
            Some(self.parse_expr_or()?)
        } else {
            None
        };
        Ok(Statement::Update { table, assignments, filter })
    }

    fn parse_delete(&mut self) -> DbResult<Statement> {
        self.expect_kw("FROM")?;
        let table = self.expect_ident()?;
        let filter = if self.match_kw("WHERE") {
            Some(self.parse_expr_or()?)
        } else {
            None
        };
        Ok(Statement::Delete { table, filter })
    }

    fn parse_expr_or(&mut self) -> DbResult<Expr> {
        let mut left = self.parse_expr_and()?;
        while self.match_kw("OR") {
            let right = self.parse_expr_and()?;
            left = Expr::Binary { left: Box::new(left), op: BinOp::Or, right: Box::new(right) };
        }
        Ok(left)
    }

    fn parse_expr_and(&mut self) -> DbResult<Expr> {
        let mut left = self.parse_expr_not()?;
        while self.match_kw("AND") {
            let right = self.parse_expr_not()?;
            left = Expr::Binary { left: Box::new(left), op: BinOp::And, right: Box::new(right) };
        }
        Ok(left)
    }

    fn parse_expr_not(&mut self) -> DbResult<Expr> {
        if self.match_kw("NOT") {
            let inner = self.parse_expr_not()?;
            return Ok(Expr::Not(Box::new(inner)));
        }
        self.parse_expr_cmp()
    }

    fn parse_expr_cmp(&mut self) -> DbResult<Expr> {
        let left = self.parse_expr_add()?;
        if self.match_kw("IS") {
            let negated = self.match_kw("NOT");
            self.expect_kw("NULL")?;
            let expr = Expr::IsNull(Box::new(left));
            return Ok(if negated { Expr::Not(Box::new(expr)) } else { expr });
        }
        let op = match self.peek() {
            Tok::Eq => Some(BinOp::Eq),
            Tok::Neq => Some(BinOp::Neq),
            Tok::Lt => Some(BinOp::Lt),
            Tok::Le => Some(BinOp::Le),
            Tok::Gt => Some(BinOp::Gt),
            Tok::Ge => Some(BinOp::Ge),
            _ => None,
        };
        if let Some(op) = op {
            self.advance();
            let right = self.parse_expr_add()?;
            Ok(Expr::Binary { left: Box::new(left), op, right: Box::new(right) })
        } else {
            Ok(left)
        }
    }

    fn parse_expr_add(&mut self) -> DbResult<Expr> {
        let mut left = self.parse_expr_mul()?;
        loop {
            let op = match self.peek() {
                Tok::Plus => BinOp::Add,
                Tok::Minus => BinOp::Sub,
                _ => break,
            };
            self.advance();
            let right = self.parse_expr_mul()?;
            left = Expr::Binary { left: Box::new(left), op, right: Box::new(right) };
        }
        Ok(left)
    }

    fn parse_expr_mul(&mut self) -> DbResult<Expr> {
        let mut left = self.parse_expr_atom()?;
        loop {
            let op = match self.peek() {
                Tok::Star => BinOp::Mul,
                Tok::Slash => BinOp::Div,
                _ => break,
            };
            self.advance();
            let right = self.parse_expr_atom()?;
            left = Expr::Binary { left: Box::new(left), op, right: Box::new(right) };
        }
        Ok(left)
    }

    fn parse_expr_atom(&mut self) -> DbResult<Expr> {
        if self.peek() == &Tok::LParen {
            self.advance();
            let e = self.parse_expr_or()?;
            self.expect_tok(Tok::RParen)?;
            return Ok(e);
        }
        match self.advance() {
            Tok::Int(v) => Ok(Expr::Literal(Value::Int(v))),
            Tok::Float(v) => Ok(Expr::Literal(Value::Float(v))),
            Tok::Str(s) => Ok(Expr::Literal(Value::Text(s))),
            Tok::Ident(s) if s.eq_ignore_ascii_case("TRUE") => Ok(Expr::Literal(Value::Bool(true))),
            Tok::Ident(s) if s.eq_ignore_ascii_case("FALSE") => Ok(Expr::Literal(Value::Bool(false))),
            Tok::Ident(s) if s.eq_ignore_ascii_case("NULL") => Ok(Expr::Literal(Value::Null)),
            Tok::Ident(col) => Ok(Expr::Column(col)),
            other => Err(DbError::SyntaxError {
                pos: self.cur_pos(),
                message: format!("unexpected expression atom {:?}", other),
            }),
        }
    }
}
