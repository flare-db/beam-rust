/*
 * Licensed to the Apache Software Foundation (ASF) under one
 * or more contributor license agreements.  See the NOTICE file
 * distributed with this work for additional information
 * regarding copyright ownership.  The ASF licenses this file
 * to you under the Apache License, Version 2.0 (the
 * "License"); you may not use this file except in compliance
 * with the License.  You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing,
 * software distributed under the License is distributed on an
 * "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
 * KIND, either express or implied.  See the License for the
 * specific language governing permissions and limitations
 * under the License.
 */

//! Subquery alias pass-through node for Beam SQL.

use std::cmp::Ordering;
use std::fmt;
use std::sync::Arc;

use arrow_io::ArrowRecordBatch;
use beam::values::PCollection;
use beam::{Error, Result};
use datafusion::common::{DFSchemaRef, TableReference, plan_err};
use datafusion::logical_expr::{Expr, LogicalPlan, UserDefinedLogicalNodeCore};

use crate::rel::{BeamRelNode, SqlRelContext, as_beam_rel, indent_plan};

/// Preserves a table or subquery alias schema while forwarding its input PCollection unchanged.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct BeamSubqueryAliasRel {
    input: Arc<LogicalPlan>,
    alias: TableReference,
    schema: DFSchemaRef,
}

impl BeamSubqueryAliasRel {
    /// Creates a subquery alias node preserving the aliased DataFusion schema.
    pub(crate) fn new(input: Arc<LogicalPlan>, alias: TableReference, schema: DFSchemaRef) -> Self {
        Self {
            input,
            alias,
            schema,
        }
    }

    /// Returns the aliased input logical plan.
    #[cfg(test)]
    pub(crate) fn input(&self) -> &Arc<LogicalPlan> {
        &self.input
    }

    /// Returns the alias table reference.
    #[cfg(test)]
    pub(crate) fn alias(&self) -> &TableReference {
        &self.alias
    }
}

impl BeamRelNode for BeamSubqueryAliasRel {
    /// Forwards the child PCollection without adding a runtime transform.
    fn build_ptransform(
        &self,
        context: &SqlRelContext<'_>,
    ) -> Result<PCollection<ArrowRecordBatch>> {
        let input_rel = as_beam_rel(&self.input).map_err(|err| Error::msg(err.to_string()))?;
        input_rel.build_ptransform(context)
    }

    /// Formats the alias and child plan for logging.
    fn explain(&self) -> String {
        let child = as_beam_rel(&self.input)
            .map(BeamRelNode::explain)
            .unwrap_or_else(|_| self.input.display_indent().to_string());
        format!(
            "BeamSubqueryAliasRel(alias=[{}])\n{}",
            self.alias,
            indent_plan(&child)
        )
    }
}

impl UserDefinedLogicalNodeCore for BeamSubqueryAliasRel {
    fn name(&self) -> &str {
        "BeamSubqueryAliasRel"
    }

    fn inputs(&self) -> Vec<&LogicalPlan> {
        vec![self.input.as_ref()]
    }

    fn schema(&self) -> &DFSchemaRef {
        &self.schema
    }

    fn expressions(&self) -> Vec<Expr> {
        Vec::new()
    }

    fn fmt_for_explain(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "BeamSubqueryAliasRel: alias=[{}]", self.alias)
    }

    fn with_exprs_and_inputs(
        &self,
        exprs: Vec<Expr>,
        inputs: Vec<LogicalPlan>,
    ) -> datafusion::error::Result<Self> {
        if !exprs.is_empty() {
            return plan_err!(
                "BeamSubqueryAliasRel expects 0 expressions, got {}",
                exprs.len()
            );
        }
        let mut inputs_iter = inputs.into_iter();
        let Some(input) = inputs_iter.next() else {
            return plan_err!("BeamSubqueryAliasRel expects exactly 1 input, got 0");
        };
        if inputs_iter.next().is_some() {
            return plan_err!("BeamSubqueryAliasRel expects exactly 1 input");
        }
        Ok(Self {
            input: Arc::new(input),
            alias: self.alias.clone(),
            schema: Arc::clone(&self.schema),
        })
    }
}

impl PartialOrd for BeamSubqueryAliasRel {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        match self.alias.to_string().cmp(&other.alias.to_string()) {
            Ordering::Equal => self.input.partial_cmp(&other.input),
            ord => Some(ord),
        }
        .filter(|cmp| *cmp != Ordering::Equal || self == other)
    }
}
