//! Formatting options kept for API compatibility. The new renderer manages
//! its own indentation; these options are accepted and ignored.

use std::fmt;
use std::fmt::{Display, Formatter};

const INDENT: &str = "                                                                ";

#[derive(Clone)]
pub struct FormatOptions {
    indent: &'static str,
    inc_indent: usize,
}

impl FormatOptions {
    pub fn new(inc_indent: usize) -> Self {
        Self {
            indent: "",
            inc_indent,
        }
    }

    pub fn inc_nesting(&self) -> Self {
        FormatOptions {
            indent: &INDENT[..self.indent.len() + self.inc_indent],
            ..*self
        }
    }
}

impl Display for FormatOptions {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.indent)
    }
}
