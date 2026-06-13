# Spatial Price Transmission in Indian Onion Wholesale Markets

## Problem Statement

Onion is among the most politically sensitive food commodities in India. Sharp, sudden price swings trigger consumer hardship, farmer distress, and policy crises — sometimes within the same season. Despite a well-documented network of wholesale mandis connected by road and rail, it is not well understood how quickly and completely a price shock at one market propagates to others, whether all markets are genuinely integrated or whether some consistently lag, and whether volatility spills over the same way price levels do.

This study uses daily modal prices from four AGMARKNET wholesale mandis — Lasalgaon (Maharashtra, primary supply), Mandsaur (Madhya Pradesh, secondary supply), Azadpur (Delhi, North India demand hub), and Hubli-Amaragol (Karnataka, South India redistribution centre) — to quantify spatial price transmission across the full onion supply chain from production to terminal consumption.

The four mandis together span the West production belt, the Central Rabi supply zone, and the two largest consumption corridors in North and South India, making them a representative cross-section of the national market.

## Why It Matters

**For traders and wholesalers:** Understanding lead-lag relationships between mandis tells arbitrageurs where price information originates and how long the window for a profitable trade remains open. A half-life of 7 days at the fastest-adjusting mandi means the arbitrage window is short; at slower mandis the window is wider but the risk of adverse moves before convergence is also higher.

**For procurement and supply chain teams:** If Lasalgaon prices move first and other mandis follow with a predictable delay, procurement managers can use Lasalgaon as an early warning indicator, adjusting forward purchase quantities or hedging exposure before prices fully transmit downstream.

**For government intervention:** Most onion price interventions — buffer stock releases, export bans, market fees — are targeted at specific mandis or states. If markets are tightly integrated (one common stochastic trend, fast error correction), a well-timed intervention at the price-leader mandi can stabilise the national price level; if integration is partial, the same intervention may have limited reach.

**For agricultural policy research:** India lacks an organised commodity derivatives market for onion. Evidence on the degree of market integration and the asymmetry of price transmission (do prices rise faster than they fall?) is foundational input for any policy discussion on price stabilisation mechanisms, contract farming frameworks, or minimum support price design.

## Approach

The study builds a balanced daily panel (Jan 2022 to Nov 2025, approximately 710 trading days) using archival AGMARKNET data, applies a data-quality pipeline to handle grade-label changes and stale entries, then estimates a Vector Error Correction Model to characterise long-run integration and short-run adjustment dynamics. Extensions cover asymmetric price transmission, transaction-cost thresholds, volatility spillovers via DCC-GARCH, and market connectedness via the Diebold-Yilmaz generalised forecast-error variance decomposition framework.
