# Nationwide healthcare knowledge base: data inventory

**Purpose:** define the complete data scope Raahat needs before choosing or filling a hosting platform. This is an inventory and collection specification; it does not claim the records have already been collected. It covers all 28 Indian states and 8 union territories, plus national programs.

## 1. Coverage model

Create one jurisdiction record for each state/UT below, with official name, code, aliases, capital/administrative name where useful, languages, official health department, State Health Agency (SHA) and emergency/help contacts. Keep national records separate and explicitly link them to every jurisdiction where applicable.

| Type | Jurisdictions |
|---|---|
| States (28) | Andhra Pradesh (IN-AP); Arunachal Pradesh (IN-AR); Assam (IN-AS); Bihar (IN-BR); Chhattisgarh (IN-CT); Goa (IN-GA); Gujarat (IN-GJ); Haryana (IN-HR); Himachal Pradesh (IN-HP); Jharkhand (IN-JH); Karnataka (IN-KA); Kerala (IN-KL); Madhya Pradesh (IN-MP); Maharashtra (IN-MH); Manipur (IN-MN); Meghalaya (IN-ML); Mizoram (IN-MZ); Nagaland (IN-NL); Odisha (IN-OD); Punjab (IN-PB); Rajasthan (IN-RJ); Sikkim (IN-SK); Tamil Nadu (IN-TN); Telangana (IN-TG); Tripura (IN-TR); Uttar Pradesh (IN-UP); Uttarakhand (IN-UT); West Bengal (IN-WB) |
| Union territories (8) | Andaman and Nicobar Islands (IN-AN); Chandigarh (IN-CH); Dadra and Nagar Haveli and Daman and Diu (IN-DH); NCT of Delhi (IN-DL); Jammu and Kashmir (IN-JK); Ladakh (IN-LA); Lakshadweep (IN-LD); Puducherry (IN-PY) |

Track coverage separately for **schemes, hospitals, clinical facilities, procedures/costs, medicines/prices, pharmacies, emergency/help services, financial assistance, and crowdfunding**. A source being available for a jurisdiction does not mean its records have been collected or verified.

## 2. Record groups and required fields

Every publishable record needs: stable ID; record type; canonical name and local/alternate names; jurisdiction(s); source ID and direct source URL; evidence excerpt or document reference; collected-at, last-verified-at and next-review/expiry dates; verification state; source authority; language; active/inactive state; and a change history. Preserve the source's own identifier and wording where available. Store unknown values as unknown, never infer them.

### A. Government health schemes and entitlements

Include central/national schemes, each state/UT's health-assurance schemes, central/state converged schemes, employee/occupation schemes (for example ESIC, CGHS, ECHS and applicable worker-welfare programs), senior-citizen entitlements, and any health-specific state benefits found in official catalogs. Keep a scheme record per distinct program and a separate jurisdiction mapping; do not create a fake state scheme just because a national program applies there.

Required fields:
- official scheme name, short name, scheme owner/department, scheme identifier and official notification/order;
- national/state/UT/occupation scope, eligible jurisdictions, implementing agency, and whether it is active, paused, closed or superseded;
- eligible population, age/income/occupation/residency/card conditions, household definition and exclusions;
- benefit type, cap, per-person/per-family unit, benefit period, package limits and covered care (inpatient, day-care, outpatient, diagnostics, medicines, transport);
- empanelment/referral requirements, portability, cashless/reimbursement process, co-pay and non-covered charges;
- overlap/stacking rules with other schemes, including the authoritative rule and effective date;
- application/enrolment steps, eligibility-check URL, required documents, renewal/deadline rules, local office/hospital helpdesk, verified helpline and grievance route;
- effective-from/to dates, last notification, change summary, source evidence and review interval.

### B. Patient financial assistance and grants

Inventory national and state relief funds and disease-specific assistance administered by government or public institutions (including RAN/HMCPF and each state Chief Minister's Relief Fund where health assistance is offered). Capture: administering authority; eligible disease/treatment/person; income/residency/insurance exclusions; grant cap and whether it is one-time; pre-approval rules; hospital restrictions; application stages; required estimates, certificates and identity documents; official forms/portal; office/helpline; disbursement/payee rules; appeal/contact; effective period; source and verification dates. Never promise approval or a fixed turnaround.

### C. Hospitals and healthcare facilities

Maintain a general facility identity record and separate time-sensitive relationships for scheme empanelment, specialties and services. Cover public and private hospitals, medical colleges, community/rural health facilities, clinics, diagnostic centres, blood banks, pharmacies and other facilities the product actually routes users to.

Facility fields: official facility/HFR/NHA/state registration IDs; canonical and local names; facility type and ownership; full address, locality, district, state/UT, PIN code, coordinates and geocoding source; phone, website and public contact desk; specialties, services, emergency capability, accessibility and operating hours if officially published; facility status; source, evidence and verification dates.

Separate scheme-link fields: scheme ID, empanelment status (active/inactive/pending/unknown), approved specialties/packages, effective dates, source and last confirmation. **A facility's registration in a general registry does not establish scheme empanelment.** Record contact and status checks with timestamps; do not imply a listing guarantees admission, bed availability or cashless approval.

### D. Procedures, packages and cost references

Store official package IDs/codes, procedure names and aliases, specialty, clinical setting, package rate and currency, state-specific rate where applicable, inclusions/exclusions, implants/consumables, pre/post-hospitalisation conditions, referral/pre-authorisation requirements, double-billing rules, effective dates and source. Store public benchmark costs separately from a hospital quote. For user-facing estimates show the rate source/date, geography and what may not be included; do not present a benchmark as a guaranteed bill.

### E. Medicines, devices and regulated prices

Product identity: generic/INN/salt, brand names, strength, dosage form, pack size, manufacturer, medicine/device classification and regulatory identifiers where published. Price observations must be separate, dated records: price type (MRP, NPPA ceiling, Jan Aushadhi MRP, AMRIT price or observed retail price), exact pack/strength, amount, effective/observed date, source and expiry. Keep price caps distinct from a seller's current selling price. Do not provide dosing, substitutions or treatment advice.

### F. Medicine and care access points

For Jan Aushadhi, AMRIT, government pharmacies and other verified public-access services: outlet ID/name, program/operator, address, jurisdiction/district/PIN, coordinates, hours, phone, services, official locator link, source, and verification date. Keep stock/availability as a separate short-lived observation with product, outlet, in-stock/out-of-stock/unknown status, observation time and expiry. Never infer stock from a price list or store listing.

### G. Diagnostics, blood, transport and other practical access

Where Raahat provides referrals, add official/public diagnostic and blood-bank locations, ambulance/medical transport services, dialysis/oncology or other relevant access programs. Capture facility identity/location/contact, service offered, eligibility/referral requirement, service hours, official locator, coverage area, cost/entitlement if published, source and verification date. Keep emergency contact numbers distinct from non-emergency help desks.

### H. Emergency contacts, helpdesks and grievance routes

National and state/UT emergency numbers, ambulance services, scheme helplines, SHA/NHA contacts, hospital Ayushman Mitra desks, consumer/patient grievance authorities, insurance/ESIC/CGHS support, and official complaint portals. Store number/URL, service purpose, jurisdiction, hours/languages, call cost if stated, escalation steps, source and last test/verification date. Only use numbers confirmed on an official source; show when a number was last checked.

### I. Patient rights and navigation playbooks

Evidence-backed steps for cashless denial, balance billing disputes, estimate review, written denial requests, discharge/records requests, grievance escalation, charity-bed access where legally applicable, and scheme pre-authorisation/appeals. Each step needs jurisdiction, triggering condition, responsible authority, documents/evidence to retain, order of escalation, time limits (if official), contact/portal, source, language version and review date. Clearly distinguish legal rights, scheme rules and practical suggestions; do not create legal or medical advice.

### J. Medical crowdfunding and nonprofit assistance

For each platform/charity: legal entity, official website, medical campaign eligibility, identity/medical documentation, platform fee and payment processing charges, disbursement route/timing, refund/cancellation rules, tax statements (only if officially explained), privacy/data terms, complaints, service geography, terms URL and last-verified date. Keep commercial platform listings neutral and disclose that listing is not an endorsement. Do not claim a fundraiser is verified unless the platform confirms it.

### K. Sources, evidence and update history

Source registry fields: source ID; publisher/owner and authority type; official domain; page/API/catalog URL; jurisdictions and categories; access method (API, open dataset, portal, first-party page, manual); terms/licence; robots/usage check; authentication/onboarding requirement; expected update cadence; last checked/success/error; enabled state. Evidence fields: fetched URL/title/time, published/effective date, content hash, relevant excerpt/fields, parser version, verification result, reviewer/action and record IDs affected. Keep prior values and explain changes rather than silently overwriting them.

### L. Local-language names and search aliases

For user-searchable schemes, hospitals, places, procedures and medicines, keep official English name, official/local-language names where published, common transliterations and spelling aliases. Include district and city aliases, PIN code mappings, jurisdiction code, and source for aliases. Translate navigation text separately from legal/eligibility claims; a translated claim needs the same source and review trail as the source-language claim.

## 3. Refresh targets (initial operating policy)

These are proposed maximum review intervals; a shorter official update cycle or detected change takes precedence.

| Data | Initial target | On change / expiry |
|---|---:|---|
| Emergency numbers and critical helplines | 30 days | Recheck immediately; flag if unconfirmed |
| PM-JAY/state scheme eligibility, caps and application rules | 30 days; check notifications weekly | Expire affected claim and create review candidate |
| Hospital facility identity/contact | 90 days | Keep listing with stale label until reconfirmed |
| Scheme empanelment and approved specialties | 14 days where data access permits | Mark unknown/stale; never assume still active |
| Procedure/package prices and rules | 30 days and each official revision | Retain dated versions; stop showing expired prices as current |
| NPPA/Jan Aushadhi/AMRIT product prices | 30 days and each price-list release | Preserve price type and effective date |
| Pharmacy stock / local availability | Hours to 1 day if source supports it | Expire quickly; show unknown when stale |
| Crowdfunding fees, eligibility and terms | 30 days | Suspend recommendation if source or terms cannot be confirmed |
| Patient-rights process, forms and grievance contacts | 90 days and every notification | Recheck before presenting a time limit or legal claim |
| Facility, diagnostic and service locator details | 90 days | Retain source and visibly date last confirmation |

## 4. Source hierarchy and collection rules

1. Prefer the responsible central/state/UT department, SHA, statutory regulator, official portal, official notification or government open-data resource.
2. Use official API or downloadable datasets when terms and access allow. Record the access method and exact resource/version. Public search pages are not assumed to permit bulk scraping.
3. Use first-party hospital/platform pages only for their own location, service or terms. Treat commercial listings as informational, not endorsements.
4. Keep a source/evidence link on each claim. Search snippets and unsourced third-party aggregators are discovery aids, not verification.
5. If sources conflict, the record becomes needs-review; keep both evidence items and route it for review. Automated checks can compare and flag; they must not invent missing fields.
6. Separate relatively stable facts (scheme owner) from dynamic facts (empanelment, contact, price, stock) so each can expire independently.

## 5. Nationwide completeness checklist

A jurisdiction/category is **discovered** when an authoritative source and access path are recorded; **collected** when records are imported; **verified** when required fields and source evidence have been checked; and **fresh** only while the relevant TTL is valid. Do not label a state/UT as covered from a national source link alone.

Before calling the directory nationwide, report by all 36 jurisdictions and each data group: source status; records collected; records verified; stale/expired count; missing required-field count; last successful refresh; and unresolved access gaps. For national records, explicitly list applicability rather than copying the record 36 times.

## 6. Out of scope for this knowledge base

Do not store identifiable patient records, Aadhaar, medical reports, prescriptions, payment data or WhatsApp message histories in the public catalog. Do not store clinical diagnosis/treatment advice, medication dosage instructions, or unverified availability/approval promises. Those belong outside this directory and require separate safeguards and consent.

## 7. Current branch baseline

The current branch has source/coverage groundwork and a small legacy dataset (15 scheme records, 50 hospital records and 93 medicine records). That baseline is not nationwide record coverage. This document defines what must be gathered, verified and kept fresh before claiming nationwide coverage.
