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

//! Beam transforms and DataFusion stream adapters used by SQL relational nodes.

pub(crate) mod aggregate;
pub(crate) mod join;

use std::fmt;
use std::sync::{Arc, Mutex};

use arrow_array::RecordBatch;
use arrow_io::{ArrowRecordBatch, ArrowRecordBatchPCollectionExt};
use arrow_schema::{Schema as ArrowSchema, SchemaRef};
use beam::coders::{BeamIterable, DefaultCoder};
use beam::internals::PipelineInternals;
use beam::pipeline::{Pipeline, PipelineError};
use beam::transforms::{DoFn, ProcessContext};
use beam::values::{IsBounded, PCollection};
use beam::{Error, Result};
use datafusion::common::DataFusionError;
use datafusion::execution::TaskContext;
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_expr_common::metrics;
use datafusion::physical_plan::repartition::BatchPartitioner;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::streaming::{PartitionStream, StreamingTableExec};
use datafusion::physical_plan::{ExecutionPlan, SendableRecordBatchStream};
use futures::StreamExt;

/// Hash-partitions each Arrow batch by its key expressions.
pub(crate) struct PartitionFn {
    num_partitions: usize,
    key_expressions: Vec<Arc<dyn PhysicalExpr>>,
    partitioner: Option<BatchPartitioner>,
}

impl PartitionFn {
    /// Creates a hash partitioner for `num_partitions` buckets over `key_expressions`.
    pub(crate) fn new(num_partitions: usize, key_expressions: Vec<Arc<dyn PhysicalExpr>>) -> Self {
        Self {
            num_partitions,
            key_expressions,
            partitioner: None,
        }
    }

    /// Splits `batch` into `(partition_id, batch)` pairs by hashing its key columns.
    fn partition_batch(&mut self, batch: RecordBatch) -> Result<Vec<(i32, RecordBatch)>> {
        let partitioner = self
            .partitioner
            .as_mut()
            .ok_or_else(|| Error::msg("PartitionFn::setup was not called"))?;

        partitioner
            .partition_iter(batch)
            .map_err(Error::from)?
            .map(|piece| {
                piece
                    .map(|(id, batch)| (id as i32, batch))
                    .map_err(Error::from)
            })
            .collect()
    }
}

impl Clone for PartitionFn {
    /// Clones the key configuration; each worker builds its own partitioner in `setup`.
    fn clone(&self) -> Self {
        Self {
            num_partitions: self.num_partitions,
            key_expressions: self.key_expressions.clone(),
            partitioner: None,
        }
    }
}

impl DoFn for PartitionFn {
    type In = ArrowRecordBatch;
    type Out = (i32, ArrowRecordBatch);

    fn setup(&mut self) -> Result {
        // DataFusion's hash partitioner clones the Arc handles once per bundle setup.
        self.partitioner = Some(
            BatchPartitioner::new_hash_partitioner(
                self.key_expressions.clone(),
                self.num_partitions,
                metrics::Time::new(),
            )
            .map_err(Error::from)?,
        );
        Ok(())
    }

    fn process_element(
        &mut self,
        batch: Self::In,
        ctx: &mut ProcessContext<'_, Self::Out>,
    ) -> Result {
        self.partition_batch(batch.into_inner())?
            .into_iter()
            .try_for_each(|(id, piece)| ctx.emit((id, ArrowRecordBatch::new(piece))))
    }
}

/// Lazily streams a [`BeamIterable`] of Arrow batches into DataFusion.
struct BeamIterablePartition {
    schema: SchemaRef,
    // `PartitionStream::execute` takes `&self`, while `BeamIterable` is consumed once.
    iterable: Mutex<Option<BeamIterable<ArrowRecordBatch>>>,
}

impl fmt::Debug for BeamIterablePartition {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BeamIterablePartition")
            .field("schema", &self.schema)
            .finish()
    }
}

impl PartitionStream for BeamIterablePartition {
    fn schema(&self) -> &SchemaRef {
        &self.schema
    }

    fn execute(&self, _ctx: Arc<TaskContext>) -> SendableRecordBatchStream {
        let iterable = match self.iterable.lock() {
            Ok(mut guard) => guard.take().ok_or_else(|| {
                DataFusionError::Execution(
                    "BeamIterablePartition cannot be executed more than once".to_string(),
                )
            }),
            Err(_) => Err(DataFusionError::Execution(
                "BeamIterablePartition lock was poisoned".to_string(),
            )),
        };

        let stream = match iterable {
            Ok(iterable) => futures::stream::iter(iterable.into_iter().map(|batch| {
                batch
                    .map(ArrowRecordBatch::into_inner)
                    .map_err(|err| DataFusionError::Execution(err.to_string()))
            }))
            .boxed(),
            Err(err) => futures::stream::once(futures::future::ready(Err(err))).boxed(),
        };

        Box::pin(RecordBatchStreamAdapter::new(
            Arc::clone(&self.schema),
            stream,
        ))
    }
}

/// Wraps a [`BeamIterable`] of Arrow batches in a single-partition DataFusion [`ExecutionPlan`].
pub(crate) fn beam_iterable_exec(
    schema: SchemaRef,
    iterable: BeamIterable<ArrowRecordBatch>,
) -> Result<Arc<dyn ExecutionPlan>> {
    let partition: Arc<dyn PartitionStream> = Arc::new(BeamIterablePartition {
        schema: Arc::clone(&schema),
        iterable: Mutex::new(Some(iterable)),
    });
    Ok(Arc::new(StreamingTableExec::try_new(
        schema,
        vec![partition],
        None,
        [],
        false,
        None,
    )?))
}

/// Executes a Datafusion physical plan and returns all non-empty output batches.
///
/// Collects the stream before returning so downstream fused `DoFn`s never enter a second
/// `futures::executor::block_on` scope on the same thread.
pub(crate) fn execute_plan(
    plan: &dyn ExecutionPlan,
    task_ctx: Arc<TaskContext>,
) -> Result<Vec<ArrowRecordBatch>> {
    let mut stream = plan.execute(0, task_ctx)?;
    futures::executor::block_on(async {
        let mut batches = Vec::new();
        while let Some(batch) = stream.next().await {
            let batch = batch?;
            if batch.num_rows() > 0 {
                batches.push(ArrowRecordBatch::new(batch));
            }
        }
        Ok(batches)
    })
}

/// Records an invalid construction error on `pipeline` and returns an empty placeholder output.
pub(crate) fn invalid_transform_output(
    pipeline: &Pipeline,
    reason: impl Into<String>,
) -> PCollection<ArrowRecordBatch> {
    let name = pipeline.scope_name().unwrap_or_default();
    pipeline.record_construction_error(PipelineError::InvalidConstruction {
        transform_id: name.clone(),
        reason: reason.into(),
    });
    let coder_id = ArrowRecordBatch::register_coder(pipeline);
    pipeline
        .add_pcollection(&format!("{name}.out"), &coder_id, IsBounded::Bounded)
        .with_arrow_schema(&ArrowSchema::empty())
}
