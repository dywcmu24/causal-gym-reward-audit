"""Real-world naming templates for abstract causal datasets."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class DomainTemplate:
    name: str
    context_blurb: str
    treatment_name: str
    outcome_name: str
    covariate_pool: tuple[str, ...]


def _domain(name: str, treatment: str, outcome: str, covariates: str) -> DomainTemplate:
    return DomainTemplate(
        name,
        "This observational dataset records a real-world intervention and its surrounding conditions. "
        "The analysis should answer: {causal_question}",
        treatment,
        outcome,
        tuple(covariates.split()),
    )


DOMAINS: tuple[DomainTemplate, ...] = (
    _domain(
        "Signup flow A/B test",
        "signup_flow_variant",
        "activation_7d",
        "device_type country_code referral_channel account_age_days sessions_prior",
    ),
    _domain(
        "Checkout A/B test",
        "checkout_layout_variant",
        "purchase_completed",
        "cart_value_usd item_count device_type returning_customer traffic_source",
    ),
    _domain(
        "Notification A/B test",
        "push_notification_variant",
        "retention_30d",
        "platform tenure_days prior_opens local_hour subscription_tier",
    ),
    _domain(
        "Hypertension treatment",
        "antihypertensive_prescribed",
        "systolic_bp_12wk",
        "age_years bmi baseline_systolic_bp smoking_status diabetes_history",
    ),
    _domain(
        "Cholesterol therapy",
        "statin_initiated",
        "ldl_cholesterol_mgdl",
        "age_years baseline_ldl_mgdl bmi cardiovascular_history adherence_score",
    ),
    _domain(
        "Vaccination study",
        "vaccine_received",
        "infection_within_90d",
        "age_years prior_infection comorbidity_index exposure_score region_code",
    ),
    _domain(
        "Paid search campaign",
        "paid_search_exposed",
        "revenue_30d_usd",
        "prior_spend_usd site_visits customer_tenure_days device_type market_region",
    ),
    _domain(
        "Email promotion",
        "promo_email_sent",
        "order_value_14d_usd",
        "past_orders loyalty_tier days_since_purchase email_open_rate region_code",
    ),
    _domain(
        "Influencer campaign",
        "influencer_ad_exposed",
        "brand_searches_7d",
        "follower_count engagement_rate age_years market_region prior_brand_interest",
    ),
    _domain(
        "Minimum wage panel",
        "minimum_wage_increase",
        "employment_rate",
        "county_income_usd population industry_mix unemployment_prior urban_share",
    ),
    _domain(
        "Tax credit panel",
        "tax_credit_eligible",
        "household_spend_usd",
        "household_income_usd household_size state_code debt_usd employment_status",
    ),
    _domain(
        "Transit expansion",
        "rail_service_launched",
        "commute_time_minutes",
        "population_density car_ownership median_income_usd distance_to_center baseline_commute_minutes",
    ),
    _domain(
        "Tutoring program",
        "tutoring_assigned",
        "math_score_endline",
        "math_score_baseline attendance_rate grade_level household_income_usd school_id",
    ),
    _domain(
        "Class size policy",
        "small_class_assigned",
        "reading_score",
        "baseline_reading_score teacher_experience_years grade_level school_id english_learner",
    ),
    _domain(
        "Scholarship offer",
        "scholarship_offered",
        "college_enrolled",
        "gpa_baseline household_income_usd first_generation distance_to_campus counselor_visits",
    ),
    _domain(
        "Fertilizer trial",
        "fertilizer_applied",
        "crop_yield_kg_ha",
        "soil_ph rainfall_mm field_area_ha seed_variety nitrogen_baseline",
    ),
    _domain(
        "Irrigation program",
        "drip_irrigation_used",
        "water_use_liters_ha",
        "rainfall_mm soil_moisture crop_type field_slope farm_size_ha",
    ),
    _domain(
        "Pest control trial",
        "biopesticide_applied",
        "harvest_loss_pct",
        "pest_count_baseline rainfall_mm crop_type field_area_ha farmer_experience_years",
    ),
    _domain(
        "Basketball lineup",
        "small_ball_lineup",
        "points_per_possession",
        "opponent_rating rest_days home_game pace_prior injury_count",
    ),
    _domain(
        "Soccer pressing strategy",
        "high_press_used",
        "expected_goals",
        "opponent_strength home_match rest_days possession_prior injuries",
    ),
    _domain(
        "Baseball pitching change",
        "reliever_inserted",
        "runs_allowed_next_inning",
        "pitch_count score_margin batter_quality bullpen_rest park_factor",
    ),
    _domain(
        "Warehouse automation",
        "robot_picking_enabled",
        "orders_per_hour",
        "order_backlog shift_length_hours worker_count sku_count average_item_weight_kg",
    ),
    _domain(
        "Delivery routing",
        "dynamic_routing_used",
        "delivery_minutes",
        "route_distance_km stop_count traffic_index vehicle_type weather_score",
    ),
    _domain(
        "Inventory policy",
        "reorder_policy_changed",
        "stockout_rate",
        "demand_forecast units_on_hand lead_time_days supplier_score seasonality_index",
    ),
    _domain(
        "Manager training",
        "manager_training_completed",
        "team_attrition_90d",
        "team_size manager_tenure_years engagement_score salary_band remote_share",
    ),
    _domain(
        "Remote work policy",
        "remote_work_eligible",
        "productivity_score",
        "role_family tenure_years prior_productivity manager_id commute_km",
    ),
    _domain(
        "Referral bonus",
        "referral_bonus_offered",
        "qualified_hires_30d",
        "department_size open_roles prior_referrals recruiter_load location_code seniority_level",
    ),
    _domain(
        "Home energy rebate",
        "insulation_rebate_received",
        "energy_use_kwh",
        "home_area_sqft building_age_years heating_type climate_zone prior_energy_kwh",
    ),
    _domain(
        "Solar installation",
        "solar_panels_installed",
        "grid_import_kwh",
        "roof_area_sqft household_size climate_zone prior_grid_import_kwh income_usd",
    ),
    _domain(
        "Air quality regulation",
        "emissions_rule_active",
        "pm25_ug_m3",
        "temperature_c wind_speed_ms industrial_sites traffic_volume population_density",
    ),
)


def rename_for_domain(
    df: pd.DataFrame, treatment: str, outcome: str, seed: int
) -> tuple[pd.DataFrame, DomainTemplate, dict[str, str]]:
    """Choose a template and bijectively rename all columns."""

    if treatment == outcome or treatment not in df.columns or outcome not in df.columns:
        raise ValueError("treatment and outcome must be distinct columns in df")
    if not df.columns.is_unique:
        raise ValueError("df columns must be unique")

    template = DOMAINS[int(np.random.default_rng(seed).integers(len(DOMAINS)))]
    rename_map = {treatment: template.treatment_name, outcome: template.outcome_name}
    used = set(rename_map.values())
    covariates = [column for column in df.columns if column not in {treatment, outcome}]
    for index, column in enumerate(covariates):
        base = template.covariate_pool[index % len(template.covariate_pool)]
        cycle = index // len(template.covariate_pool) + 1
        new = base if cycle == 1 else f"{base}_{cycle}"
        while new in used:
            cycle += 1
            new = f"{base}_{cycle}"
        rename_map[column] = new
        used.add(new)
    return df.rename(columns=rename_map), template, rename_map
