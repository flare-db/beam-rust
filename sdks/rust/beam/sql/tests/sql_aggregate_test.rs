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

use std::sync::Arc;

use arrow_array::{Array, Float64Array, Int64Array, RecordBatch, StringArray};
use arrow_io::{ArrowRecordBatch, ArrowRecordBatchPCollectionExt};
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use beam::coders::DefaultCoder;
use beam::pipeline::Pipeline;
use beam::transforms::{Create, FlatMap};
use beam::values::{IsBounded, PCollectionTuple};
use sql::SqlTransform;
use testing::{TestPipeline, passert};

fn sales_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("country", DataType::Utf8, true),
        Field::new("region", DataType::Utf8, false),
        Field::new("amount", DataType::Int64, true),
    ]))
}

fn sales_batches() -> (SchemaRef, Vec<ArrowRecordBatch>) {
    let schema = sales_schema();
    let batch1 = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(StringArray::from(vec![Some("US"), Some("IN"), Some("US")])),
            Arc::new(StringArray::from(vec!["west", "south", "east"])),
            Arc::new(Int64Array::from(vec![Some(10), Some(20), Some(30)])),
        ],
    )
    .expect("sales batch 1");
    let batch2 = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(StringArray::from(vec![Some("IN"), Some("UK"), None])),
            Arc::new(StringArray::from(vec!["south", "north", "west"])),
            Arc::new(Int64Array::from(vec![Some(50), None, Some(100)])),
        ],
    )
    .expect("sales batch 2");
    (
        schema,
        vec![ArrowRecordBatch::new(batch1), ArrowRecordBatch::new(batch2)],
    )
}

#[tokio::test]
async fn sql_group_by_aggregates_across_batches_and_partitions() {
    let pipeline = TestPipeline::new();
    let (schema, batches) = sales_batches();
    let sales = pipeline
        .apply("CreateSales", Create::new(batches))
        .with_arrow_schema(&schema);
    let input = PCollectionTuple::of("sales", &sales);

    let output = input.apply(
        "Sql",
        SqlTransform::query(
            "SELECT country, SUM(amount) AS total, COUNT(amount) AS cnt \
             FROM sales \
             GROUP BY country",
        )
        .with_partition_size(2),
    );
    let output_schema = output.arrow_schema().expect("SQL output schema");
    assert_eq!(
        output_schema
            .fields()
            .iter()
            .map(|field| field.name().as_str())
            .collect::<Vec<_>>(),
        ["country", "total", "cnt"]
    );

    let rows = output.apply(
        "Collect",
        FlatMap::new(|batch: ArrowRecordBatch| {
            let countries = batch
                .column(0)
                .as_any()
                .downcast_ref::<StringArray>()
                .expect("country");
            let totals = batch
                .column(1)
                .as_any()
                .downcast_ref::<Int64Array>()
                .expect("total");
            let counts = batch
                .column(2)
                .as_any()
                .downcast_ref::<Int64Array>()
                .expect("cnt");
            (0..batch.num_rows())
                .map(|index| {
                    (
                        countries
                            .is_valid(index)
                            .then(|| countries.value(index).to_string()),
                        totals.is_valid(index).then(|| totals.value(index)),
                        counts.value(index),
                    )
                })
                .collect::<Vec<_>>()
        }),
    );

    passert::that("AssertAggRows", &rows).contains_in_any_order([
        (Some("US".to_string()), Some(40), 2),
        (Some("IN".to_string()), Some(70), 2),
        (Some("UK".to_string()), None, 0),
        (None, Some(100), 1),
    ]);

    pipeline.run().await.expect("pipeline and assertions");
}

#[tokio::test]
async fn sql_having_and_multi_key_group_by_filter_aggregated_groups() {
    let pipeline = TestPipeline::new();
    let (schema, batches) = sales_batches();
    let sales = pipeline
        .apply("CreateSales", Create::new(batches))
        .with_arrow_schema(&schema);

    let output = sales.apply(
        "Sql",
        SqlTransform::query(
            "SELECT country, region, SUM(amount) AS total, AVG(amount) AS avg_amount \
             FROM PCOLLECTION \
             WHERE country IS NOT NULL \
             GROUP BY country, region \
             HAVING SUM(amount) >= 30",
        )
        .with_partition_size(2),
    );

    let rows = output.apply(
        "Collect",
        FlatMap::new(|batch: ArrowRecordBatch| {
            let countries = batch
                .column(0)
                .as_any()
                .downcast_ref::<StringArray>()
                .expect("country");
            let regions = batch
                .column(1)
                .as_any()
                .downcast_ref::<StringArray>()
                .expect("region");
            let totals = batch
                .column(2)
                .as_any()
                .downcast_ref::<Int64Array>()
                .expect("total");
            let avgs = batch
                .column(3)
                .as_any()
                .downcast_ref::<Float64Array>()
                .expect("avg_amount");
            (0..batch.num_rows())
                .map(|index| {
                    (
                        countries.value(index).to_string(),
                        regions.value(index).to_string(),
                        totals.value(index),
                        avgs.value(index) as i64,
                    )
                })
                .collect::<Vec<_>>()
        }),
    );

    passert::that("AssertHavingRows", &rows).contains_in_any_order([
        ("US".to_string(), "east".to_string(), 30, 30),
        ("IN".to_string(), "south".to_string(), 70, 35),
    ]);

    pipeline.run().await.expect("pipeline and assertions");
}

#[tokio::test]
async fn sql_global_aggregation_and_empty_input_return_expected_rows() {
    let pipeline = TestPipeline::new();
    let (schema, batches) = sales_batches();
    let sales = pipeline
        .apply("CreateSales", Create::new(batches))
        .with_arrow_schema(&schema);

    let global_output = sales.apply(
        "SqlGlobal",
        SqlTransform::query(
            "SELECT COUNT(*) AS row_cnt, SUM(amount) AS total, MIN(amount) AS min_amt, MAX(amount) AS max_amt \
             FROM PCOLLECTION",
        ),
    );
    let global_rows = global_output.apply(
        "CollectGlobal",
        FlatMap::new(|batch: ArrowRecordBatch| {
            let counts = batch
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .expect("row_cnt");
            let totals = batch
                .column(1)
                .as_any()
                .downcast_ref::<Int64Array>()
                .expect("total");
            let mins = batch
                .column(2)
                .as_any()
                .downcast_ref::<Int64Array>()
                .expect("min_amt");
            let maxs = batch
                .column(3)
                .as_any()
                .downcast_ref::<Int64Array>()
                .expect("max_amt");
            (0..batch.num_rows())
                .map(|index| {
                    (
                        counts.value(index),
                        totals.is_valid(index).then(|| totals.value(index)),
                        mins.is_valid(index).then(|| mins.value(index)),
                        maxs.is_valid(index).then(|| maxs.value(index)),
                    )
                })
                .collect::<Vec<_>>()
        }),
    );
    passert::that("AssertGlobalRows", &global_rows).contains_in_any_order([(
        6,
        Some(210),
        Some(10),
        Some(100),
    )]);

    let empty_sales = pipeline
        .apply(
            "CreateEmptySales",
            Create::new(Vec::<ArrowRecordBatch>::new()),
        )
        .with_arrow_schema(&schema);
    let empty_global = empty_sales.apply(
        "SqlEmptyGlobal",
        SqlTransform::query("SELECT COUNT(*) AS row_cnt, SUM(amount) AS total FROM PCOLLECTION"),
    );
    let empty_global_rows = empty_global.apply(
        "CollectEmptyGlobal",
        FlatMap::new(|batch: ArrowRecordBatch| {
            let counts = batch
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .expect("row_cnt");
            let totals = batch
                .column(1)
                .as_any()
                .downcast_ref::<Int64Array>()
                .expect("total");
            (0..batch.num_rows())
                .map(|index| {
                    (
                        counts.value(index),
                        totals.is_valid(index).then(|| totals.value(index)),
                    )
                })
                .collect::<Vec<_>>()
        }),
    );
    passert::that("AssertEmptyGlobalRows", &empty_global_rows).contains_in_any_order([(0, None)]);

    pipeline.run().await.expect("pipeline and assertions");
}

#[tokio::test]
async fn sql_select_distinct_and_join_followed_by_group_by_execute() {
    let pipeline = TestPipeline::new();
    let (schema, batches) = sales_batches();
    let sales = pipeline
        .apply("CreateSales", Create::new(batches))
        .with_arrow_schema(&schema);

    let distinct_out = sales.apply(
        "SqlDistinct",
        SqlTransform::query("SELECT DISTINCT region FROM PCOLLECTION"),
    );
    let distinct_rows = distinct_out.apply(
        "CollectDistinct",
        FlatMap::new(|batch: ArrowRecordBatch| {
            let regions = batch
                .column(0)
                .as_any()
                .downcast_ref::<StringArray>()
                .expect("region");
            (0..batch.num_rows())
                .map(|index| regions.value(index).to_string())
                .collect::<Vec<_>>()
        }),
    );
    passert::that("AssertDistinctRows", &distinct_rows).contains_in_any_order([
        "west".to_string(),
        "south".to_string(),
        "east".to_string(),
        "north".to_string(),
    ]);

    let tax_schema = Arc::new(Schema::new(vec![
        Field::new("country", DataType::Utf8, false),
        Field::new("multiplier", DataType::Int64, false),
    ]));
    let tax_batch = ArrowRecordBatch::new(
        RecordBatch::try_new(
            Arc::clone(&tax_schema),
            vec![
                Arc::new(StringArray::from(vec!["US", "IN"])),
                Arc::new(Int64Array::from(vec![2, 3])),
            ],
        )
        .expect("tax batch"),
    );
    let tax = pipeline
        .apply("CreateTax", Create::new(vec![tax_batch]))
        .with_arrow_schema(&tax_schema);

    let tuple = PCollectionTuple::of("sales", &sales).and("tax", &tax);
    let join_agg_out = tuple.apply(
        "SqlJoinAgg",
        SqlTransform::query(
            "SELECT s.country, SUM(s.amount * t.multiplier) AS weighted_total \
             FROM sales s JOIN tax t ON s.country = t.country \
             GROUP BY s.country",
        ),
    );
    let join_agg_rows = join_agg_out.apply(
        "CollectJoinAgg",
        FlatMap::new(|batch: ArrowRecordBatch| {
            let countries = batch
                .column(0)
                .as_any()
                .downcast_ref::<StringArray>()
                .expect("country");
            let totals = batch
                .column(1)
                .as_any()
                .downcast_ref::<Int64Array>()
                .expect("weighted_total");
            (0..batch.num_rows())
                .map(|index| (countries.value(index).to_string(), totals.value(index)))
                .collect::<Vec<_>>()
        }),
    );
    passert::that("AssertJoinAggRows", &join_agg_rows)
        .contains_in_any_order([("US".to_string(), 80), ("IN".to_string(), 210)]);

    pipeline.run().await.expect("pipeline and assertions");
}

#[test]
fn sql_aggregate_expansion_builds_two_stage_pipeline_and_rejects_unbounded_global() {
    let pipeline = Pipeline::new();
    let (schema, batches) = sales_batches();
    let sales = pipeline
        .apply("CreateSales", Create::new(batches))
        .with_arrow_schema(&schema);
    let _output = sales.apply(
        "Sql",
        SqlTransform::query("SELECT country, SUM(amount) FROM PCOLLECTION GROUP BY country"),
    );

    let proto = pipeline.to_proto();
    let components = proto.components.expect("components");
    let names = components
        .transforms
        .values()
        .map(|transform| transform.unique_name.as_str())
        .collect::<Vec<_>>();
    assert!(
        names.iter().any(|name| name.contains("/PartialAggregate")),
        "missing PartialAggregate step: {names:?}"
    );
    assert!(
        names
            .iter()
            .any(|name| name.contains("/PartitionByGroupKeys")),
        "missing PartitionByGroupKeys step: {names:?}"
    );
    assert!(
        names.iter().any(|name| name.contains("/GroupByPartition")),
        "missing GroupByPartition shuffle: {names:?}"
    );
    assert!(
        names.iter().any(|name| name.contains("/FinalAggregate")),
        "missing FinalAggregate step: {names:?}"
    );

    let unbounded_pipeline = Pipeline::new();
    let unbounded_sales = unbounded_pipeline
        .add_pcollection::<ArrowRecordBatch>(
            "UnboundedSales",
            &ArrowRecordBatch::register_coder(&unbounded_pipeline),
            IsBounded::Unbounded,
        )
        .with_arrow_schema(&schema);
    let _ = unbounded_sales.apply(
        "SqlUnbounded",
        SqlTransform::query("SELECT country, SUM(amount) FROM PCOLLECTION GROUP BY country"),
    );
    let error = unbounded_pipeline
        .validate()
        .expect_err("unbounded global window aggregate must fail validation");
    assert!(
        error
            .to_string()
            .contains("Unbounded input with global windowing and default trigger is not supported"),
        "{error}"
    );
}
