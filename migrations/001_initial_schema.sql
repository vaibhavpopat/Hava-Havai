-- Raahat single-database schema. Apply with scripts/migrate_postgres.py.


CREATE TABLE IF NOT EXISTS kb_jurisdictions (
    code TEXT PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    jurisdiction_type TEXT NOT NULL CHECK (jurisdiction_type IN ('state', 'union_territory')),
    aliases TEXT[] NOT NULL DEFAULT '{}',
    is_active BOOLEAN NOT NULL DEFAULT TRUE
);

INSERT INTO kb_jurisdictions (code, name, jurisdiction_type) VALUES
('IN-AP','Andhra Pradesh','state'),('IN-AR','Arunachal Pradesh','state'),('IN-AS','Assam','state'),
('IN-BR','Bihar','state'),('IN-CT','Chhattisgarh','state'),('IN-GA','Goa','state'),
('IN-GJ','Gujarat','state'),('IN-HR','Haryana','state'),('IN-HP','Himachal Pradesh','state'),
('IN-JH','Jharkhand','state'),('IN-KA','Karnataka','state'),('IN-KL','Kerala','state'),
('IN-MP','Madhya Pradesh','state'),('IN-MH','Maharashtra','state'),('IN-MN','Manipur','state'),
('IN-ML','Meghalaya','state'),('IN-MZ','Mizoram','state'),('IN-NL','Nagaland','state'),
('IN-OD','Odisha','state'),('IN-PB','Punjab','state'),('IN-RJ','Rajasthan','state'),
('IN-SK','Sikkim','state'),('IN-TN','Tamil Nadu','state'),('IN-TG','Telangana','state'),
('IN-TR','Tripura','state'),('IN-UP','Uttar Pradesh','state'),('IN-UT','Uttarakhand','state'),
('IN-WB','West Bengal','state'),('IN-AN','Andaman and Nicobar Islands','union_territory'),
('IN-CH','Chandigarh','union_territory'),('IN-DH','Dadra and Nagar Haveli and Daman and Diu','union_territory'),
('IN-DL','NCT of Delhi','union_territory'),('IN-JK','Jammu and Kashmir','union_territory'),
('IN-LA','Ladakh','union_territory'),('IN-LD','Lakshadweep','union_territory'),
('IN-PY','Puducherry','union_territory')
ON CONFLICT (code) DO NOTHING;

CREATE TABLE IF NOT EXISTS kb_coverage_matrix (
    category TEXT NOT NULL CHECK (category IN ('schemes', 'hospitals', 'medicine_access', 'crowdfunding')),
    jurisdiction_code TEXT NOT NULL REFERENCES kb_jurisdictions(code),
    coverage_status TEXT NOT NULL CHECK (coverage_status IN ('not_started', 'source_discovery', 'partial', 'national_source', 'verified')),
    source_ids TEXT[] NOT NULL DEFAULT '{}',
    record_count INTEGER NOT NULL DEFAULT 0,
    last_ingested_at TIMESTAMPTZ,
    last_verified_at TIMESTAMPTZ,
    notes TEXT,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (category, jurisdiction_code)
);
INSERT INTO kb_coverage_matrix (category,jurisdiction_code,coverage_status,notes)
SELECT 'schemes', code, CASE WHEN code IN ('IN-KA','IN-MH','IN-GJ') THEN 'partial' ELSE 'source_discovery' END,
       CASE WHEN code IN ('IN-KA','IN-MH','IN-GJ') THEN 'Existing state records require fresh source verification.' ELSE 'State/UT scheme inventory not yet curated.' END
FROM kb_jurisdictions ON CONFLICT (category,jurisdiction_code) DO NOTHING;
INSERT INTO kb_coverage_matrix (category,jurisdiction_code,coverage_status,notes)
SELECT 'hospitals', code, CASE WHEN code IN ('IN-KA','IN-MH','IN-GJ') THEN 'partial' ELSE 'source_discovery' END,
       CASE WHEN code IN ('IN-KA','IN-MH','IN-GJ') THEN 'Existing hospital subset; empanelment must be refreshed.' ELSE 'Official directory source and state listing coverage need validation.' END
FROM kb_jurisdictions ON CONFLICT (category,jurisdiction_code) DO NOTHING;
INSERT INTO kb_coverage_matrix (category,jurisdiction_code,coverage_status,notes)
SELECT 'medicine_access', code, 'national_source', 'National PMBI/NPPA catalog sources; local stock and outlet availability remain time-sensitive.'
FROM kb_jurisdictions ON CONFLICT (category,jurisdiction_code) DO NOTHING;
INSERT INTO kb_coverage_matrix (category,jurisdiction_code,coverage_status,notes)
SELECT 'crowdfunding', code, 'source_discovery', 'Commercial platforms require first-party terms, fees, eligibility, and policy verification.'
FROM kb_jurisdictions ON CONFLICT (category,jurisdiction_code) DO NOTHING;
-- Link each jurisdiction's coverage row to the official national source registries.
-- Statuses remain partial/source_discovery until jurisdictional records are actually ingested and checked.
UPDATE kb_coverage_matrix
SET source_ids = ARRAY(SELECT DISTINCT ref FROM unnest(source_ids || ARRAY['nha_pmjay','myscheme_gov']::text[]) AS refs(ref)),
    notes = CASE WHEN COALESCE(notes, '') LIKE '%national sources linked%' THEN notes
                 ELSE concat_ws(' ', notes, 'Official national sources linked; state and UT scheme records still need jurisdiction-level verification.') END,
    updated_at = now()
WHERE category = 'schemes'
  AND (NOT source_ids @> ARRAY['nha_pmjay','myscheme_gov']::text[] OR COALESCE(notes, '') NOT LIKE '%national sources linked%');

UPDATE kb_coverage_matrix
SET source_ids = ARRAY(SELECT DISTINCT ref FROM unnest(source_ids || ARRAY['nha_hospitals','abdm_hfr','data_gov_nhp_hospitals']::text[]) AS refs(ref)),
    notes = CASE WHEN COALESCE(notes, '') LIKE '%national directories linked%' THEN notes
                 ELSE concat_ws(' ', notes, 'NHA HEM 2.0, ABDM HFR, and Open Government Data national directories linked; hospital records still need intake and active PM-JAY empanelment verification.') END,
    updated_at = now()
WHERE category = 'hospitals'
  AND (NOT source_ids @> ARRAY['nha_hospitals','abdm_hfr','data_gov_nhp_hospitals']::text[] OR COALESCE(notes, '') NOT LIKE '%national directories linked%');

UPDATE kb_coverage_matrix
SET source_ids = ARRAY(SELECT DISTINCT ref FROM unnest(source_ids || ARRAY['pmbi_janaushadhi','nppa_india','hll_amrit']::text[]) AS refs(ref)),
    updated_at = now()
WHERE category = 'medicine_access'
  AND NOT source_ids @> ARRAY['pmbi_janaushadhi','nppa_india','hll_amrit']::text[];

UPDATE kb_coverage_matrix
SET source_ids = ARRAY(SELECT DISTINCT ref FROM unnest(source_ids || ARRAY['milaap_crowdfund']::text[]) AS refs(ref)),
    notes = CASE WHEN COALESCE(notes, '') LIKE '%platform source linked%' THEN notes
                 ELSE concat_ws(' ', notes, 'National platform source linked; each platform fee, eligibility, and terms still need first-party verification.') END,
    updated_at = now()
WHERE category = 'crowdfunding'
  AND (NOT source_ids @> ARRAY['milaap_crowdfund']::text[] OR COALESCE(notes, '') NOT LIKE '%platform source linked%');
CREATE INDEX IF NOT EXISTS kb_coverage_status_idx ON kb_coverage_matrix (category,coverage_status,jurisdiction_code);

CREATE TABLE IF NOT EXISTS kb_sources (
    source_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    publisher TEXT,
    base_domain TEXT NOT NULL,
    source_url TEXT NOT NULL,
    jurisdiction_code TEXT REFERENCES kb_jurisdictions(code),
    jurisdiction_scope TEXT NOT NULL CHECK (jurisdiction_scope IN ('national', 'state', 'union_territory', 'commercial', 'nonprofit')),
    source_type TEXT NOT NULL CHECK (source_type IN ('government', 'regulator', 'public_sector', 'commercial', 'nonprofit')),
    categories TEXT[] NOT NULL DEFAULT '{}',
    trust_level TEXT NOT NULL,
    fetch_policy TEXT NOT NULL DEFAULT 'manual' CHECK (fetch_policy IN ('manual', 'scheduled', 'api', 'sitemap', 'first_party_page')),
    terms_url TEXT,
    robots_checked_at TIMESTAMPTZ,
    last_checked_at TIMESTAMPTZ,
    last_success_at TIMESTAMPTZ,
    last_error TEXT,
    is_enabled BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS kb_sources_jurisdiction_idx ON kb_sources (jurisdiction_code, jurisdiction_scope, is_enabled);
CREATE INDEX IF NOT EXISTS kb_sources_domain_idx ON kb_sources (base_domain);

CREATE TABLE IF NOT EXISTS kb_ingestion_runs (
    run_id BIGSERIAL PRIMARY KEY,
    source_id TEXT NOT NULL REFERENCES kb_sources(source_id),
    category TEXT NOT NULL,
    started_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    completed_at TIMESTAMPTZ,
    status TEXT NOT NULL CHECK (status IN ('running', 'succeeded', 'partial', 'failed', 'blocked')),
    records_seen INTEGER NOT NULL DEFAULT 0,
    candidates_created INTEGER NOT NULL DEFAULT 0,
    records_updated INTEGER NOT NULL DEFAULT 0,
    error_summary TEXT,
    report JSONB NOT NULL DEFAULT '{}'::jsonb
);
CREATE INDEX IF NOT EXISTS kb_ingestion_runs_source_idx ON kb_ingestion_runs (source_id, started_at DESC);

CREATE TABLE IF NOT EXISTS kb_evidence (
    evidence_id BIGSERIAL PRIMARY KEY,
    source_id TEXT NOT NULL REFERENCES kb_sources(source_id),
    source_url TEXT NOT NULL,
    source_title TEXT,
    fetched_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    source_published_at TIMESTAMPTZ,
    content_hash TEXT,
    supporting_quotes TEXT[] NOT NULL DEFAULT '{}',
    excerpt TEXT,
    verification_status TEXT NOT NULL DEFAULT 'pending' CHECK (verification_status IN ('pending', 'verified', 'rejected', 'needs_human_review', 'expired')),
    reviewer_note TEXT,
    verified_at TIMESTAMPTZ,
    expires_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (source_id, source_url, content_hash)
);
CREATE INDEX IF NOT EXISTS kb_evidence_status_expiry_idx ON kb_evidence (verification_status, expires_at);
CREATE INDEX IF NOT EXISTS kb_evidence_source_idx ON kb_evidence (source_id, fetched_at DESC);

CREATE TABLE IF NOT EXISTS kb_catalog_metadata (
    category TEXT PRIMARY KEY,
    payload JSONB NOT NULL DEFAULT '{}'::jsonb,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS kb_catalog_records (
    record_id TEXT PRIMARY KEY,
    category TEXT NOT NULL,
    name TEXT NOT NULL,
    jurisdiction_code TEXT REFERENCES kb_jurisdictions(code),
    state TEXT,
    district TEXT,
    source_id TEXT,
    verified_at TIMESTAMPTZ,
    expires_at TIMESTAMPTZ,
    verification_status TEXT NOT NULL DEFAULT 'pending' CHECK (verification_status IN ('pending', 'verified', 'rejected', 'needs_human_review', 'expired')),
    search_text TEXT NOT NULL DEFAULT '',
    payload JSONB NOT NULL,
    origin TEXT NOT NULL DEFAULT 'imported',
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS kb_catalog_filter_idx ON kb_catalog_records (category, lower(state), lower(district), verification_status, is_active);
CREATE INDEX IF NOT EXISTS kb_catalog_search_idx ON kb_catalog_records USING GIN (to_tsvector('simple', search_text));
CREATE INDEX IF NOT EXISTS kb_catalog_payload_idx ON kb_catalog_records USING GIN (payload jsonb_path_ops);

CREATE TABLE IF NOT EXISTS health_schemes (
    scheme_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    short_code TEXT,
    scheme_owner TEXT,
    scope TEXT NOT NULL CHECK (scope IN ('national', 'state', 'union_territory', 'employer', 'nonprofit')),
    nationwide BOOLEAN NOT NULL DEFAULT FALSE,
    benefit_type TEXT,
    benefit_amount_inr NUMERIC(14,2),
    benefit_period TEXT,
    age_min SMALLINT,
    age_max SMALLINT,
    requires_ration_card BOOLEAN,
    eligible_card_types TEXT[] NOT NULL DEFAULT '{}',
    eligible_occupations TEXT[] NOT NULL DEFAULT '{}',
    inpatient_covered BOOLEAN,
    outpatient_covered BOOLEAN,
    hospital_restriction TEXT,
    eligibility_summary TEXT,
    exclusions_or_conditions TEXT,
    application_url TEXT,
    helpline TEXT,
    required_documents TEXT[] NOT NULL DEFAULT '{}',
    stackable_scheme_ids TEXT[] NOT NULL DEFAULT '{}',
    source_id TEXT REFERENCES kb_sources(source_id),
    evidence_id BIGINT REFERENCES kb_evidence(evidence_id),
    verification_status TEXT NOT NULL DEFAULT 'pending' CHECK (verification_status IN ('pending', 'verified', 'rejected', 'needs_human_review', 'expired')),
    verified_at TIMESTAMPTZ,
    expires_at TIMESTAMPTZ,
    search_text TEXT NOT NULL DEFAULT '',
    extra_fields JSONB NOT NULL DEFAULT '{}'::jsonb,
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS scheme_jurisdictions (
    scheme_id TEXT NOT NULL REFERENCES health_schemes(scheme_id) ON DELETE CASCADE,
    jurisdiction_code TEXT NOT NULL REFERENCES kb_jurisdictions(code),
    PRIMARY KEY (scheme_id, jurisdiction_code)
);
CREATE INDEX IF NOT EXISTS health_schemes_status_idx ON health_schemes (verification_status, is_active);
CREATE INDEX IF NOT EXISTS health_schemes_search_idx ON health_schemes USING GIN (to_tsvector('simple', search_text));
CREATE INDEX IF NOT EXISTS scheme_jurisdictions_lookup_idx ON scheme_jurisdictions (jurisdiction_code, scheme_id);

CREATE TABLE IF NOT EXISTS hospitals (
    hospital_id TEXT PRIMARY KEY,
    official_registration_id TEXT,
    name TEXT NOT NULL,
    alternate_names TEXT[] NOT NULL DEFAULT '{}',
    facility_type TEXT,
    ownership_type TEXT,
    address TEXT,
    locality TEXT,
    district TEXT,
    jurisdiction_code TEXT REFERENCES kb_jurisdictions(code),
    pincode CHAR(6),
    latitude DOUBLE PRECISION,
    longitude DOUBLE PRECISION,
    phone TEXT,
    website_url TEXT,
    specialties TEXT[] NOT NULL DEFAULT '{}',
    source_id TEXT REFERENCES kb_sources(source_id),
    evidence_id BIGINT REFERENCES kb_evidence(evidence_id),
    empanelment_status TEXT NOT NULL DEFAULT 'unknown' CHECK (empanelment_status IN ('active', 'inactive', 'unknown', 'disputed')),
    verification_status TEXT NOT NULL DEFAULT 'pending' CHECK (verification_status IN ('pending', 'verified', 'rejected', 'needs_human_review', 'expired')),
    verified_at TIMESTAMPTZ,
    expires_at TIMESTAMPTZ,
    search_text TEXT NOT NULL DEFAULT '',
    extra_fields JSONB NOT NULL DEFAULT '{}'::jsonb,
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CHECK (latitude IS NULL OR latitude BETWEEN -90 AND 90),
    CHECK (longitude IS NULL OR longitude BETWEEN -180 AND 180)
);
CREATE TABLE IF NOT EXISTS hospital_schemes (
    hospital_id TEXT NOT NULL REFERENCES hospitals(hospital_id) ON DELETE CASCADE,
    scheme_id TEXT NOT NULL REFERENCES health_schemes(scheme_id),
    empanelment_status TEXT NOT NULL DEFAULT 'unknown' CHECK (empanelment_status IN ('active', 'inactive', 'unknown', 'disputed')),
    evidence_id BIGINT REFERENCES kb_evidence(evidence_id),
    verified_at TIMESTAMPTZ,
    expires_at TIMESTAMPTZ,
    PRIMARY KEY (hospital_id, scheme_id)
);
CREATE INDEX IF NOT EXISTS hospitals_geo_lookup_idx ON hospitals (jurisdiction_code, lower(district), empanelment_status, is_active);
CREATE INDEX IF NOT EXISTS hospitals_pincode_idx ON hospitals (pincode);
CREATE INDEX IF NOT EXISTS hospitals_search_idx ON hospitals USING GIN (to_tsvector('simple', search_text));
CREATE INDEX IF NOT EXISTS hospitals_coordinates_idx ON hospitals (latitude, longitude) WHERE latitude IS NOT NULL AND longitude IS NOT NULL;
CREATE INDEX IF NOT EXISTS hospital_schemes_scheme_idx ON hospital_schemes (scheme_id, empanelment_status);

CREATE TABLE IF NOT EXISTS medicine_products (
    product_id TEXT PRIMARY KEY,
    generic_name TEXT NOT NULL,
    brand_names TEXT[] NOT NULL DEFAULT '{}',
    strength TEXT,
    formulation TEXT,
    pack_size TEXT,
    category TEXT,
    manufacturer TEXT,
    amrit_eligible BOOLEAN,
    jan_aushadhi_eligible BOOLEAN,
    source_id TEXT REFERENCES kb_sources(source_id),
    evidence_id BIGINT REFERENCES kb_evidence(evidence_id),
    verification_status TEXT NOT NULL DEFAULT 'pending' CHECK (verification_status IN ('pending', 'verified', 'rejected', 'needs_human_review', 'expired')),
    verified_at TIMESTAMPTZ,
    expires_at TIMESTAMPTZ,
    search_text TEXT NOT NULL DEFAULT '',
    extra_fields JSONB NOT NULL DEFAULT '{}'::jsonb,
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS medicine_price_observations (
    observation_id BIGSERIAL PRIMARY KEY,
    product_id TEXT NOT NULL REFERENCES medicine_products(product_id) ON DELETE CASCADE,
    price_inr NUMERIC(12,2) NOT NULL CHECK (price_inr >= 0),
    price_type TEXT NOT NULL CHECK (price_type IN ('mrp', 'nppa_ceiling', 'jan_aushadhi_mrp', 'amrit_price', 'retail_observation')),
    pack_size TEXT,
    source_id TEXT NOT NULL REFERENCES kb_sources(source_id),
    evidence_id BIGINT REFERENCES kb_evidence(evidence_id),
    observed_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    expires_at TIMESTAMPTZ
);
CREATE INDEX IF NOT EXISTS medicine_search_idx ON medicine_products USING GIN (to_tsvector('simple', search_text));
CREATE INDEX IF NOT EXISTS medicine_price_current_idx ON medicine_price_observations (product_id, price_type, observed_at DESC);

CREATE TABLE IF NOT EXISTS medicine_platforms (
    platform_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    platform_type TEXT NOT NULL CHECK (platform_type IN ('government_program', 'public_sector', 'private_retailer')),
    website_url TEXT NOT NULL,
    locator_url TEXT,
    supported_services TEXT[] NOT NULL DEFAULT '{}',
    source_id TEXT REFERENCES kb_sources(source_id),
    verification_status TEXT NOT NULL DEFAULT 'pending' CHECK (verification_status IN ('pending', 'verified', 'rejected', 'needs_human_review', 'expired')),
    verified_at TIMESTAMPTZ,
    expires_at TIMESTAMPTZ,
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    extra_fields JSONB NOT NULL DEFAULT '{}'::jsonb
);
CREATE TABLE IF NOT EXISTS medicine_availability (
    availability_id BIGSERIAL PRIMARY KEY,
    product_id TEXT NOT NULL REFERENCES medicine_products(product_id) ON DELETE CASCADE,
    platform_id TEXT NOT NULL REFERENCES medicine_platforms(platform_id),
    jurisdiction_code TEXT REFERENCES kb_jurisdictions(code),
    district TEXT,
    pincode CHAR(6),
    availability_status TEXT NOT NULL CHECK (availability_status IN ('in_stock', 'out_of_stock', 'not_listed', 'unknown')),
    observed_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    expires_at TIMESTAMPTZ,
    evidence_id BIGINT REFERENCES kb_evidence(evidence_id)
);
CREATE INDEX IF NOT EXISTS medicine_availability_lookup_idx ON medicine_availability (product_id, jurisdiction_code, lower(district), observed_at DESC);

CREATE TABLE IF NOT EXISTS crowdfunding_platforms (
    platform_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    legal_entity TEXT,
    website_url TEXT NOT NULL,
    terms_url TEXT,
    fee_summary TEXT,
    eligibility_summary TEXT,
    medical_document_requirements TEXT,
    withdrawal_and_refund_summary TEXT,
    privacy_summary TEXT,
    country_scope TEXT,
    source_id TEXT REFERENCES kb_sources(source_id),
    evidence_id BIGINT REFERENCES kb_evidence(evidence_id),
    listing_status TEXT NOT NULL DEFAULT 'pending' CHECK (listing_status IN ('listed', 'paused', 'removed', 'pending_review')),
    verification_status TEXT NOT NULL DEFAULT 'pending' CHECK (verification_status IN ('pending', 'verified', 'rejected', 'needs_human_review', 'expired')),
    verified_at TIMESTAMPTZ,
    expires_at TIMESTAMPTZ,
    disclaimer TEXT NOT NULL DEFAULT 'Independent commercial platform; listing is not an endorsement.',
    extra_fields JSONB NOT NULL DEFAULT '{}'::jsonb
);
CREATE INDEX IF NOT EXISTS crowdfunding_status_idx ON crowdfunding_platforms (listing_status, verification_status);

CREATE TABLE IF NOT EXISTS kb_review_candidates (
    candidate_id TEXT PRIMARY KEY,
    entity_type TEXT NOT NULL,
    entity_id TEXT,
    source_id TEXT REFERENCES kb_sources(source_id),
    source_url TEXT NOT NULL,
    proposed_record JSONB NOT NULL,
    evidence_quotes TEXT[] NOT NULL DEFAULT '{}',
    status TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'reviewing', 'approved', 'rejected', 'needs_human_review')),
    reviewer_note TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    reviewed_at TIMESTAMPTZ
);
CREATE INDEX IF NOT EXISTS kb_review_queue_idx ON kb_review_candidates (status, created_at DESC);

CREATE TABLE IF NOT EXISTS kb_published_evidence (
    candidate_id TEXT PRIMARY KEY REFERENCES kb_review_candidates(candidate_id) ON DELETE CASCADE,
    payload JSONB NOT NULL,
    published_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    expires_at TIMESTAMPTZ NOT NULL
);
CREATE INDEX IF NOT EXISTS kb_published_evidence_expiry_idx ON kb_published_evidence (expires_at DESC);

CREATE TABLE IF NOT EXISTS app_sessions (
    phone TEXT PRIMARY KEY,
    stage TEXT NOT NULL DEFAULT 'INTAKE',
    lang_code TEXT NOT NULL DEFAULT 'hi-IN',
    session_state JSONB NOT NULL DEFAULT '{}'::jsonb,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS processed_messages (
    message_id TEXT PRIMARY KEY,
    received_at BIGINT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS audit_cards (
    token TEXT PRIMARY KEY,
    phone TEXT NOT NULL,
    payload JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS feedback (
    id BIGSERIAL PRIMARY KEY,
    card_token TEXT,
    category TEXT NOT NULL,
    entity_name TEXT,
    details TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
