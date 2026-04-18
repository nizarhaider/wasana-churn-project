# Supplementary Transcript Dataset Guide

## Purpose

This resource documents the synthetic transcript-side dataset created for the project
`Enhancing Customer Churn Prediction in Contact Center Operations through Hybrid Explainable AI and LLMs`.

The IBM Telco churn workbook remains the primary structured churn dataset. The new CSV
adds contact-center interaction features derived from simulated call transcripts and
LLM-style annotations so both data sources can be combined in a hybrid churn model.

## Source Dataset Used

- File: `dataset/Telco_customer_churn.xlsx`
- Join key: `CustomerID`
- Customer rows detected: `7043`

## Design Assumptions

- The supplementary dataset is synthetic and proposal-safe.
- It is designed to represent outputs produced after running raw call transcripts
  through an LLM or transcript analytics pipeline.
- Existing churn-related fields in the IBM dataset are used only to make the
  synthetic transcript records realistic and aligned with customer behavior.
- The supplementary dataset is one-to-many relative to the main churn table,
  because a customer can have multiple contact-center interactions.

## Intent Taxonomy

The supplementary dataset uses exactly these 10 intent classes:

- `Billing Issue`
- `Payment`
- `Network Problem`
- `Technical Support`
- `Plan Change`
- `Renewal`
- `Service Cancellation Request`
- `Complaint`
- `Competitor Comparison / Better Offer`
- `General Inquiry`

Customers with `Churn Label = Yes` are intentionally biased toward more negative
intent patterns such as `Complaint`, `Service Cancellation Request`, and
`Competitor Comparison / Better Offer` to better simulate realistic pre-churn
contact-center behavior.

## Supplementary CSV Structure

- `interaction_id`: unique interaction record identifier
- `customer_id`: matches `CustomerID` in the IBM dataset
- `interaction_date`: synthetic call date
- `call_sequence_6m`: order of the call within a six-month window
- `transcript`: short synthetic call transcript
- `llm_summary`: compact LLM-generated summary of the conversation
- `sentiment_label`: Positive, Neutral, Negative, or Very Negative
- `sentiment_score`: numeric sentiment signal from `-1.0` to `1.0`
- `primary_intent`: main reason for contact from the fixed 10-intent taxonomy
- `secondary_intent`: optional secondary reason from the same taxonomy
- `resolution_status`: Resolved, Partially Resolved, Escalated, or Unresolved
- `escalation_flag`: Yes or No
- `churn_signal_strength`: Low, Medium, High, or Critical
- `retention_recommendation`: action suggested by the LLM layer

## Suggested Merge

Join the supplementary CSV with the IBM churn dataset using:

- Main table key: `CustomerID`
- Supplementary table key: `customer_id`

Because the supplementary file contains multiple rows per customer, you can either:

- aggregate transcript features per customer before modeling, or
- use a sequence-aware modeling approach if you want to preserve interaction history

## Proposal Note

In the report, describe this file as a synthetic LLM-enriched contact-center
interaction dataset created to simulate transcript analytics outputs where a
real transcript corpus is unavailable or restricted by privacy constraints.
