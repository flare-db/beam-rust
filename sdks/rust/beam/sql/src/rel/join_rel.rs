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

//! Join translation for Beam SQL.

use std::cmp::Ordering;
use std::fmt;
use std::sync::Arc;

use arrow_io::{ArrowRecordBatch, ArrowRecordBatchPCollectionExt};
use beam::values::{IsBounded, PCollection, PCollectionList};
use beam::{Error, Result};
use datafusion::common::{DFSchemaRef, NullEquality, plan_err};
use datafusion::logical_expr::{Expr, JoinType, LogicalPlan, UserDefinedLogicalNodeCore};

use crate::rel::{BeamRelNode, BeamSqlRelUtils, SqlRelContext, as_beam_rel, indent_plan};
use crate::transform::join::Join;

/// SQL equality join.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct BeamJoinRel {
    left: Arc<LogicalPlan>,
    right: Arc<LogicalPlan>,
    on: Vec<(Expr, Expr)>,
    join_type: JoinType,
    output_schema: DFSchemaRef,
}

impl BeamJoinRel {
    /// Creates a BeamJoinRel from DataFusion join metadata.
    pub(crate) fn new(
        left: Arc<LogicalPlan>,
        right: Arc<LogicalPlan>,
        on: Vec<(Expr, Expr)>,
        filter: Option<Expr>,
        join_type: JoinType,
        output_schema: DFSchemaRef,
        null_equality: NullEquality,
    ) -> datafusion::error::Result<Self> {
        match join_type {
            JoinType::Inner | JoinType::Left | JoinType::Right | JoinType::Full => {}
            other => {
                return plan_err!("BeamJoinRel does not support {other:?} joins");
            }
        }
        if on.is_empty() {
            return plan_err!("BeamJoinRel requires at least one equality join key");
        }
        if filter.is_some() {
            return plan_err!("BeamJoinRel supports equality ON clauses only");
        }
        if null_equality != NullEquality::NullEqualsNothing {
            return plan_err!("BeamJoinRel supports SQL NULLs as non-matching join keys only");
        }
        Ok(Self {
            left,
            right,
            on,
            join_type,
            output_schema,
        })
    }
}

impl BeamRelNode for BeamJoinRel {
    /// Expands the join into partition, co-group, and hash-join transforms.
    fn build_ptransform(
        &self,
        context: &SqlRelContext<'_>,
    ) -> Result<PCollection<ArrowRecordBatch>> {
        if context.partition_size == 0 {
            return Err(Error::msg("partition_size must be greater than zero"));
        }

        let left_rel = as_beam_rel(&self.left).map_err(|err| Error::msg(err.to_string()))?;
        let right_rel = as_beam_rel(&self.right).map_err(|err| Error::msg(err.to_string()))?;
        let left = left_rel.build_ptransform(context)?;
        let right = right_rel.build_ptransform(context)?;
        if left.is_bounded() != IsBounded::Bounded || right.is_bounded() != IsBounded::Bounded {
            return Err(Error::msg(
                "BeamJoinRel currently supports bounded inputs only",
            ));
        }
        if left.windowing_strategy_id() != right.windowing_strategy_id() {
            return Err(Error::msg(
                "BeamJoinRel requires compatible windowing strategies on both inputs",
            ));
        }

        let left_schema = self.left.schema();
        let right_schema = self.right.schema();
        let left_expressions = self
            .on
            .iter()
            .map(|(left, _)| BeamSqlRelUtils::compile_expr(left, left_schema))
            .collect::<Result<Vec<_>>>()?;
        let right_expressions = self
            .on
            .iter()
            .map(|(_, right)| BeamSqlRelUtils::compile_expr(right, right_schema))
            .collect::<Result<Vec<_>>>()?;

        let input = PCollectionList::of(left).and(right);
        let joined = input.apply(
            context.transform_name("HashJoin"),
            Join::new(left_expressions, right_expressions)
                .with_join_type(self.join_type)
                .with_num_partitions(context.partition_size),
        );
        Ok(joined.with_arrow_schema(self.output_schema.inner()))
    }

    /// Formats the join keys and child plans for logging.
    fn explain(&self) -> String {
        let condition = self
            .on
            .iter()
            .map(|(left, right)| format!("{left} = {right}"))
            .collect::<Vec<_>>()
            .join(", ");
        let join_type = format!("{:?}", self.join_type).to_ascii_lowercase();
        let left = as_beam_rel(&self.left)
            .map(BeamRelNode::explain)
            .unwrap_or_else(|_| self.left.display_indent().to_string());
        let right = as_beam_rel(&self.right)
            .map(BeamRelNode::explain)
            .unwrap_or_else(|_| self.right.display_indent().to_string());
        format!(
            "BeamJoinRel(condition=[{condition}], joinType=[{join_type}])\n{}\n{}",
            indent_plan(&left),
            indent_plan(&right)
        )
    }
}

impl UserDefinedLogicalNodeCore for BeamJoinRel {
    fn name(&self) -> &str {
        "BeamJoinRel"
    }

    fn inputs(&self) -> Vec<&LogicalPlan> {
        vec![self.left.as_ref(), self.right.as_ref()]
    }

    fn schema(&self) -> &DFSchemaRef {
        &self.output_schema
    }

    fn expressions(&self) -> Vec<Expr> {
        self.on
            .iter()
            .flat_map(|(left, right)| [left.clone(), right.clone()])
            .collect()
    }

    fn fmt_for_explain(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let condition = self
            .on
            .iter()
            .map(|(left, right)| format!("{left} = {right}"))
            .collect::<Vec<_>>()
            .join(", ");
        let join_type = format!("{:?}", self.join_type).to_ascii_lowercase();
        write!(
            f,
            "BeamJoinRel: condition=[{condition}], joinType=[{join_type}]"
        )
    }

    fn with_exprs_and_inputs(
        &self,
        exprs: Vec<Expr>,
        inputs: Vec<LogicalPlan>,
    ) -> datafusion::error::Result<Self> {
        let mut inputs_iter = inputs.into_iter();
        let (Some(left), Some(right)) = (inputs_iter.next(), inputs_iter.next()) else {
            return plan_err!("BeamJoinRel expects exactly 2 inputs");
        };
        if inputs_iter.next().is_some() {
            return plan_err!("BeamJoinRel expects exactly 2 inputs");
        }

        let expected_exprs = self.on.len() * 2;
        if exprs.len() != expected_exprs {
            return plan_err!(
                "BeamJoinRel expected {expected_exprs} join key expressions, got {}",
                exprs.len()
            );
        }

        let mut exprs_iter = exprs.into_iter();
        let mut on = Vec::with_capacity(self.on.len());
        while let (Some(left_expr), Some(right_expr)) = (exprs_iter.next(), exprs_iter.next()) {
            on.push((left_expr, right_expr));
        }

        Ok(Self {
            left: Arc::new(left),
            right: Arc::new(right),
            on,
            join_type: self.join_type,
            output_schema: Arc::clone(&self.output_schema),
        })
    }
}

impl PartialOrd for BeamJoinRel {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        match format!("{:?}", self.join_type).cmp(&format!("{:?}", other.join_type)) {
            Ordering::Equal => match self.on.partial_cmp(&other.on) {
                Some(Ordering::Equal) => match self.left.partial_cmp(&other.left) {
                    Some(Ordering::Equal) => self.right.partial_cmp(&other.right),
                    ord => ord,
                },
                ord => ord,
            },
            ord => Some(ord),
        }
        .filter(|cmp| *cmp != Ordering::Equal || self == other)
    }
}
