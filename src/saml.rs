// SAML 2.0 authentication support

use crate::{AuthError, Result};
use async_trait::async_trait;
use base64::{Engine as _, engine::general_purpose};
use dashmap::DashMap;
// Using samael for SAML support
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;
use time::OffsetDateTime;

/// SAML authentication provider trait
#[async_trait]
pub trait SamlProvider: Send + Sync {
    /// Get the provider name
    fn name(&self) -> &str;

    /// Generate SAML authentication request
    fn create_auth_request(&self) -> Result<SamlAuthRequest>;

    /// Parse and validate a SAML response **for the login this SP started**.
    ///
    /// `expected_request_id` is the [`SamlAuthRequest::request_id`] stored
    /// when the flow began; the response's `InResponseTo` must match it.
    /// When RelayState is used, `expected_relay_state` is the issued value and
    /// `received_relay_state` the one the IdP sent back.
    ///
    /// Each accepted assertion ID is recorded in the provider's
    /// [`AssertionReplayCache`] and a second presentation is rejected.
    async fn validate_response(
        &self,
        saml_response: &str,
        expected_request_id: &str,
        expected_relay_state: Option<&str>,
        received_relay_state: Option<&str>,
    ) -> Result<SamlAssertion>;

    /// Get SP metadata XML
    fn get_metadata(&self) -> Result<String>;
}

/// Record of consumed assertion IDs, used to reject replayed SAML assertions.
///
/// An assertion ID is remembered until the assertion itself expires, after
/// which signature/condition validation rejects it anyway. The default
/// [`InMemoryReplayCache`] is **per process**: a deployment with several
/// instances behind a load balancer must back this with shared storage (e.g.
/// Redis `SET key 1 NX PXAT <expiry>`), or a captured assertion can be
/// replayed against a different instance.
#[async_trait]
pub trait AssertionReplayCache: Send + Sync {
    /// Atomically record `assertion_id` as consumed until `expires_at`.
    ///
    /// Returns `Ok(true)` if it was not already recorded (first use) and
    /// `Ok(false)` if it was (replay).
    async fn check_and_insert(
        &self,
        assertion_id: &str,
        expires_at: OffsetDateTime,
    ) -> Result<bool>;
}

/// In-process [`AssertionReplayCache`] (see the trait docs for its
/// multi-instance limitation). Expired entries are pruned as new ones arrive.
#[derive(Default)]
pub struct InMemoryReplayCache {
    seen: DashMap<String, OffsetDateTime>,
}

impl InMemoryReplayCache {
    /// Prune once the map holds this many entries.
    const PRUNE_THRESHOLD: usize = 1024;

    pub fn new() -> Self {
        Self::default()
    }

    /// Number of remembered assertion IDs.
    pub fn len(&self) -> usize {
        self.seen.len()
    }

    /// Whether no assertion IDs are remembered.
    pub fn is_empty(&self) -> bool {
        self.seen.is_empty()
    }

    /// Drop entries whose assertion has expired.
    pub fn prune_expired(&self) {
        let now = OffsetDateTime::now_utc();
        self.seen.retain(|_, expires_at| *expires_at > now);
    }
}

#[async_trait]
impl AssertionReplayCache for InMemoryReplayCache {
    async fn check_and_insert(
        &self,
        assertion_id: &str,
        expires_at: OffsetDateTime,
    ) -> Result<bool> {
        use dashmap::mapref::entry::Entry;

        let now = OffsetDateTime::now_utc();
        if self.seen.len() >= Self::PRUNE_THRESHOLD {
            self.prune_expired();
        }
        let first_use = match self.seen.entry(assertion_id.to_string()) {
            Entry::Occupied(mut entry) => {
                if *entry.get() > now {
                    false
                } else {
                    // A stale entry for an expired assertion: reuse the slot.
                    entry.insert(expires_at);
                    true
                }
            }
            Entry::Vacant(entry) => {
                entry.insert(expires_at);
                true
            }
        };
        Ok(first_use)
    }
}

/// How long a consumed assertion ID is remembered beyond its
/// `NotOnOrAfter`, covering clock skew tolerated by validation.
const REPLAY_SKEW: time::Duration = time::Duration::minutes(5);

/// Upper bound on how long an assertion ID is remembered. An assertion is
/// refused [`MAX_ASSERTION_AGE`] after it was issued, however late its
/// `NotOnOrAfter` is, so this never lets a replay through.
const REPLAY_MAX_TTL: time::Duration = time::Duration::hours(24);

/// How old an assertion's `IssueInstant` may be when it is presented.
const MAX_ASSERTION_AGE: time::Duration = time::Duration::seconds(90);

/// SAML authentication request
#[derive(Debug, Clone)]
pub struct SamlAuthRequest {
    /// The SAML request XML
    pub saml_request: String,

    /// The AuthnRequest's `ID`. Store it against the user's session: the IdP
    /// echoes it back as `InResponseTo`, and comparing the two is what ties a
    /// response to a login this SP actually started. Without that correlation
    /// an attacker can feed the ACS endpoint a response minted for their own
    /// account (SSO login CSRF) or replay a captured unsolicited one.
    pub request_id: String,

    /// Relay state for tracking
    pub relay_state: Option<String>,

    /// The IdP SSO URL to redirect to
    pub redirect_url: String,
}

/// SAML assertion (user information from IdP)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SamlAssertion {
    /// The assertion's `ID` (recorded in the replay cache)
    pub assertion_id: String,

    /// Name ID (user identifier)
    pub name_id: String,

    /// Name ID format
    pub name_id_format: Option<String>,

    /// Session index (from SAML response - not stored server-side)
    /// This is part of the SAML protocol, not an Armature session
    pub session_index: Option<String>,

    /// User attributes
    pub attributes: HashMap<String, Vec<String>>,

    /// Assertion issue time (UTC; serialized as RFC 3339)
    #[serde(with = "crate::rfc3339")]
    pub issue_instant: OffsetDateTime,

    /// Assertion expiration (UTC; serialized as RFC 3339)
    #[serde(default, with = "crate::rfc3339::option")]
    pub not_on_or_after: Option<OffsetDateTime>,
}

/// SAML Service Provider configuration
///
/// `sp_private_key` is redacted from `Debug` output.
#[derive(Clone)]
pub struct SamlConfig {
    /// Entity ID (SP identifier)
    pub entity_id: String,

    /// Assertion Consumer Service URL (callback URL)
    pub acs_url: String,

    /// Single Logout Service URL
    pub sls_url: Option<String>,

    /// IdP metadata URL or XML
    pub idp_metadata: IdpMetadata,

    /// SP certificate (PEM format)
    pub sp_certificate: Option<String>,

    /// SP private key (PEM format)
    pub sp_private_key: Option<String>,

    /// Contact information
    pub contact_person: Option<ContactInfo>,

    /// Allow unsigned assertions (not recommended for production).
    ///
    /// When set, no IdP signature is checked at all, so **anyone** can log in
    /// as anyone. Issuer, audience, validity window, recipient and
    /// `InResponseTo` are still enforced.
    pub allow_unsigned_assertions: bool,

    /// Accept responses that do not correspond to an AuthnRequest this SP
    /// issued (IdP-initiated SSO).
    ///
    /// Defaults to `false`. Responses are validated through
    /// [`SamlProvider::validate_response`] with the ID of the AuthnRequest
    /// that started the flow, and their `InResponseTo` must match. Turning
    /// this on additionally enables
    /// [`SamlServiceProvider::validate_unsolicited_response`]; do so only if
    /// the deployment genuinely uses IdP-initiated SSO — nothing ties an
    /// unsolicited response to the browser session receiving it.
    pub allow_idp_initiated: bool,

    /// Required assertion attributes
    pub required_attributes: Vec<String>,
}

impl fmt::Debug for SamlConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SamlConfig")
            .field("entity_id", &self.entity_id)
            .field("acs_url", &self.acs_url)
            .field("sls_url", &self.sls_url)
            .field("idp_metadata", &self.idp_metadata)
            .field("sp_certificate", &self.sp_certificate)
            .field(
                "sp_private_key",
                &self.sp_private_key.as_ref().map(|_| "<redacted>"),
            )
            .field("contact_person", &self.contact_person)
            .field("allow_unsigned_assertions", &self.allow_unsigned_assertions)
            .field("allow_idp_initiated", &self.allow_idp_initiated)
            .field("required_attributes", &self.required_attributes)
            .finish()
    }
}

/// IdP metadata source
#[derive(Debug, Clone)]
pub enum IdpMetadata {
    /// URL to fetch metadata from
    Url(String),

    /// Raw XML metadata
    Xml(String),
}

/// Contact information for SP metadata
#[derive(Debug, Clone)]
pub struct ContactInfo {
    pub contact_type: String,
    pub given_name: String,
    pub surname: String,
    pub email: String,
}

impl SamlConfig {
    /// Create a new SAML configuration
    pub fn new(entity_id: String, acs_url: String, idp_metadata: IdpMetadata) -> Self {
        Self {
            entity_id,
            acs_url,
            sls_url: None,
            idp_metadata,
            sp_certificate: None,
            sp_private_key: None,
            contact_person: None,
            allow_unsigned_assertions: false,
            allow_idp_initiated: false,
            required_attributes: Vec::new(),
        }
    }

    /// Set Single Logout Service URL
    pub fn with_sls_url(mut self, url: String) -> Self {
        self.sls_url = Some(url);
        self
    }

    /// Set SP certificate and private key
    pub fn with_keys(mut self, certificate: String, private_key: String) -> Self {
        self.sp_certificate = Some(certificate);
        self.sp_private_key = Some(private_key);
        self
    }

    /// Set contact information
    pub fn with_contact(mut self, contact: ContactInfo) -> Self {
        self.contact_person = Some(contact);
        self
    }

    /// Allow unsigned assertions (not recommended)
    pub fn allow_unsigned(mut self, allow: bool) -> Self {
        self.allow_unsigned_assertions = allow;
        self
    }

    /// Accept unsolicited (IdP-initiated) responses. See
    /// [`SamlConfig::allow_idp_initiated`]; off by default.
    pub fn allow_idp_initiated(mut self, allow: bool) -> Self {
        self.allow_idp_initiated = allow;
        self
    }

    /// Set required attributes
    pub fn with_required_attributes(mut self, attributes: Vec<String>) -> Self {
        self.required_attributes = attributes;
        self
    }
}

/// SAML Service Provider implementation
pub struct SamlServiceProvider {
    name: String,
    config: SamlConfig,
    /// This SP's entity ID, ACS URL and validation settings, checked once.
    sp_config: samael::SpConfig,
    /// IdP metadata parsed exactly once at construction (for the `IdpMetadata::Xml`
    /// case) instead of re-parsing on every auth request. `None` for
    /// `IdpMetadata::Url`, which is unsupported (fetching is unimplemented) and
    /// errors per request.
    idp_entity: Option<samael::EntityDescriptor>,
    /// Validates responses against the IdP metadata, or says why it can't (for
    /// example when the metadata carries no signing certificate). Kept as a
    /// value so that such metadata still builds a provider that can send
    /// AuthnRequests, and every response is refused.
    response_validator: std::result::Result<ResponseValidator, String>,
    /// Consumed assertion IDs (replay protection).
    replay_cache: Arc<dyn AssertionReplayCache>,
}

/// The IdP-bound samael service provider that validates responses.
struct ResponseValidator {
    sp: samael::ServiceProvider,
    /// Present only with [`SamlConfig::allow_unsigned_assertions`]; see
    /// [`sign_unverified_response`].
    unverified_signer: Option<samael::SigningCredentials>,
}

impl SamlServiceProvider {
    /// Create a new SAML service provider
    ///
    /// The ACS URL must be an `http://` or `https://` URL without a fragment.
    pub fn new(name: String, config: SamlConfig) -> Result<Self> {
        // Validate configuration
        if config.entity_id.is_empty() {
            return Err(AuthError::AuthenticationFailed(
                "Entity ID is required".to_string(),
            ));
        }

        if config.acs_url.is_empty() {
            return Err(AuthError::AuthenticationFailed(
                "ACS URL is required".to_string(),
            ));
        }

        let sp_config =
            samael::ServiceProvider::builder(config.entity_id.clone(), config.acs_url.clone())
                // samael adds its 180 s clock skew to this delay. The assertion's
                // own, tighter age limit is MAX_ASSERTION_AGE.
                .max_issue_delay(samael::SignedDuration::ZERO)
                .build_config()
                .map_err(|e| {
                    AuthError::SamlValidation(format!("Failed to build SAML service provider: {e}"))
                })?;

        // Parse the IdP metadata XML once here. The signing certificate and SSO
        // endpoint(s) used per request come from this descriptor.
        // `IdpMetadata::Url` is unsupported, so it stays `None` and the per-request
        // paths return an explicit "URL not implemented" error.
        let idp_entity = match &config.idp_metadata {
            IdpMetadata::Xml(xml) => {
                Some(samael::EntityDescriptor::from_xml(xml).map_err(|e| {
                    AuthError::SamlValidation(format!("Failed to parse IdP metadata XML: {e}"))
                })?)
            }
            IdpMetadata::Url(_) => None,
        };
        let response_validator = ResponseValidator::new(
            &sp_config,
            idp_entity.as_ref(),
            config.allow_unsigned_assertions,
        );

        Ok(Self {
            name,
            config,
            sp_config,
            idp_entity,
            response_validator,
            replay_cache: Arc::new(InMemoryReplayCache::new()),
        })
    }

    /// Use `cache` to record consumed assertion IDs instead of the default
    /// per-process [`InMemoryReplayCache`]. Multi-instance deployments must
    /// supply a shared cache.
    pub fn with_replay_cache(mut self, cache: Arc<dyn AssertionReplayCache>) -> Self {
        self.replay_cache = cache;
        self
    }

    /// Validate an **unsolicited** (IdP-initiated) SAML response.
    ///
    /// Refused unless [`SamlConfig::allow_idp_initiated`] is set. There is no
    /// `InResponseTo` to correlate, so nothing binds the response to the
    /// browser presenting it; prefer SP-initiated flows and
    /// [`SamlProvider::validate_response`]. Replay protection still applies.
    pub async fn validate_unsolicited_response(
        &self,
        saml_response: &str,
    ) -> Result<SamlAssertion> {
        if !self.config.allow_idp_initiated {
            return Err(AuthError::SamlValidation(
                "unsolicited (IdP-initiated) SAML responses are disabled; enable \
                 SamlConfig::allow_idp_initiated to accept them"
                    .to_string(),
            ));
        }
        let assertion = self.validate_response_verified(saml_response, None)?;
        self.record_assertion(assertion).await
    }

    /// Record the assertion in the replay cache, rejecting a second use.
    async fn record_assertion(
        &self,
        (assertion, replay_until): (SamlAssertion, OffsetDateTime),
    ) -> Result<SamlAssertion> {
        let now = OffsetDateTime::now_utc();
        let remember_until = replay_until
            .saturating_add(REPLAY_SKEW)
            .min(now + REPLAY_MAX_TTL);
        if self
            .replay_cache
            .check_and_insert(&assertion.assertion_id, remember_until)
            .await?
        {
            Ok(assertion)
        } else {
            Err(AuthError::SamlValidation(format!(
                "SAML assertion {} has already been used (replay)",
                assertion.assertion_id
            )))
        }
    }

    /// Generate relay state
    fn generate_relay_state(&self) -> String {
        use rand::Rng;
        let mut rng = rand::rng();
        let mut bytes = [0u8; 32];
        rng.fill_bytes(&mut bytes);
        general_purpose::URL_SAFE_NO_PAD.encode(bytes)
    }
}

#[async_trait]
impl SamlProvider for SamlServiceProvider {
    fn name(&self) -> &str {
        &self.name
    }

    fn create_auth_request(&self) -> Result<SamlAuthRequest> {
        #[cfg(feature = "saml")]
        {
            self.create_auth_request_from_metadata()
        }

        // Without the `saml` feature there is no way to parse the IdP metadata or (when
        // configured) sign the AuthnRequest, so refuse rather than fabricate a request
        // pointing at a placeholder endpoint.
        #[cfg(not(feature = "saml"))]
        {
            Err(AuthError::SamlValidation(
                "SAML AuthnRequest generation requires the `saml` feature".to_string(),
            ))
        }
    }

    async fn validate_response(
        &self,
        saml_response: &str,
        expected_request_id: &str,
        expected_relay_state: Option<&str>,
        received_relay_state: Option<&str>,
    ) -> Result<SamlAssertion> {
        if let Some(expected) = expected_relay_state {
            let received = received_relay_state.ok_or_else(|| {
                AuthError::SamlValidation(
                    "SAML response is missing the RelayState issued with the AuthnRequest"
                        .to_string(),
                )
            })?;
            if !armature_core::crypto::constant_time_eq(expected.as_bytes(), received.as_bytes()) {
                return Err(AuthError::SamlValidation(
                    "SAML RelayState does not match the value issued with the AuthnRequest"
                        .to_string(),
                ));
            }
        }

        let assertion =
            self.validate_response_verified(saml_response, Some(expected_request_id))?;
        self.record_assertion(assertion).await
    }

    fn get_metadata(&self) -> Result<String> {
        // Generate SP metadata XML, emitting the optionally-configured SP properties
        // (signing KeyDescriptor, SingleLogoutService, ContactPerson) when present so
        // they are not silently dropped.
        let cfg = &self.config;

        // <KeyDescriptor use="signing"> carrying the SP certificate, when configured.
        let key_descriptor = if let Some(cert_pem) = &cfg.sp_certificate {
            let cert_b64 = pem_body(cert_pem);
            format!(
                r#"
    <KeyDescriptor use="signing">
      <ds:KeyInfo xmlns:ds="http://www.w3.org/2000/09/xmldsig#">
        <ds:X509Data>
          <ds:X509Certificate>{cert_b64}</ds:X509Certificate>
        </ds:X509Data>
      </ds:KeyInfo>
    </KeyDescriptor>"#
            )
        } else {
            String::new()
        };

        // <SingleLogoutService> when an SLS URL is configured.
        let single_logout_service = if let Some(sls_url) = &cfg.sls_url {
            format!(
                r#"
    <SingleLogoutService Binding="urn:oasis:names:tc:SAML:2.0:bindings:HTTP-Redirect"
                         Location="{sls_url}"/>"#
            )
        } else {
            String::new()
        };

        // <ContactPerson> from the configured contact information.
        let contact_person = if let Some(contact) = &cfg.contact_person {
            format!(
                r#"
  <ContactPerson contactType="{contact_type}">
    <GivenName>{given_name}</GivenName>
    <SurName>{surname}</SurName>
    <EmailAddress>{email}</EmailAddress>
  </ContactPerson>"#,
                contact_type = contact.contact_type,
                given_name = contact.given_name,
                surname = contact.surname,
                email = contact.email,
            )
        } else {
            String::new()
        };

        let metadata_xml = format!(
            r#"<?xml version="1.0"?>
<EntityDescriptor xmlns="urn:oasis:names:tc:SAML:2.0:metadata"
                  entityID="{entity_id}">
  <SPSSODescriptor protocolSupportEnumeration="urn:oasis:names:tc:SAML:2.0:protocol">{key_descriptor}{single_logout_service}
    <AssertionConsumerService Binding="urn:oasis:names:tc:SAML:2.0:bindings:HTTP-POST"
                              Location="{acs_url}"
                              index="0"/>
  </SPSSODescriptor>{contact_person}
</EntityDescriptor>"#,
            entity_id = cfg.entity_id,
            acs_url = cfg.acs_url,
        );

        Ok(metadata_xml)
    }
}

/// Build the outbound SAML AuthnRequest, resolving the IdP's SingleSignOnService endpoint
/// from the configured IdP metadata (never a hardcoded placeholder), and signing the
/// request when SP credentials (`sp_certificate` + `sp_private_key`) are configured.
#[cfg(feature = "saml")]
impl SamlServiceProvider {
    fn create_auth_request_from_metadata(&self) -> Result<SamlAuthRequest> {
        use samael::{AuthnRequestSignExt, Binding, ToXml};

        // 1. Use the IdP metadata parsed once at construction. The SingleSignOnService
        //    endpoint(s) used below live in this descriptor.
        let idp_metadata = self.idp_entity.as_ref().ok_or_else(|| {
            AuthError::SamlValidation(
                "IdP metadata must be provided as XML to generate an AuthnRequest; \
                 URL-based metadata fetching is not implemented here"
                    .to_string(),
            )
        })?;

        // 2. Resolve the real IdP SSO endpoint from metadata (prefer HTTP-Redirect, the
        //    conventional binding for sending an AuthnRequest, falling back to HTTP-POST).
        let now = samael::Timestamp::now();
        let idp_sso_url = idp_metadata
            .sso_binding_location_at(Binding::HttpRedirect, now)
            .or_else(|| idp_metadata.sso_binding_location_at(Binding::HttpPost, now))
            .ok_or_else(|| {
                AuthError::SamlValidation(
                    "IdP metadata does not contain an unexpired SingleSignOnService endpoint"
                        .to_string(),
                )
            })?;

        // 3. Build the AuthnRequest (issuer = entity_id, ACS = acs_url) addressed to the
        //    resolved IdP endpoint.
        let authn_request = self
            .sp_config
            .make_authn_request(idp_sso_url)
            .map_err(|e| {
                AuthError::SamlValidation(format!("Failed to build SAML AuthnRequest: {e}"))
            })?;

        // 4. Sign the AuthnRequest (enveloped `<ds:Signature>` carrying the SP certificate)
        //    when SP credentials are configured. `sp_private_key` and `sp_certificate` are
        //    otherwise-unused config knobs without this.
        let request_xml = if let (Some(cert_pem), Some(private_key_pem)) =
            (&self.config.sp_certificate, &self.config.sp_private_key)
        {
            let credentials = sp_signing_credentials(cert_pem, private_key_pem)?;
            authn_request.to_signed_xml(&credentials).map_err(|e| {
                AuthError::SamlValidation(format!("Failed to sign SAML AuthnRequest: {e}"))
            })?
        } else {
            authn_request.to_xml().map_err(|e| {
                AuthError::SamlValidation(format!("Failed to serialize SAML AuthnRequest: {e}"))
            })?
        };

        let encoded = general_purpose::STANDARD.encode(request_xml.as_bytes());

        Ok(SamlAuthRequest {
            saml_request: encoded,
            // The IdP echoes this back as `InResponseTo`, and the caller needs it to
            // correlate the response.
            request_id: authn_request.id,
            relay_state: Some(self.generate_relay_state()),
            redirect_url: idp_sso_url.to_string(),
        })
    }
}

/// Load the SP certificate and private key used to sign AuthnRequests.
///
/// Fails when either PEM is malformed or the certificate is not for this key.
#[cfg(feature = "saml")]
fn sp_signing_credentials(
    cert_pem: &str,
    private_key_pem: &str,
) -> Result<samael::SigningCredentials> {
    let certificate =
        samael::Certificate::from_pem(normalize_pem(cert_pem).as_bytes()).map_err(|e| {
            AuthError::SamlValidation(format!("Failed to load the SP certificate: {e}"))
        })?;
    let private_key = samael::PrivateKey::from_pem(normalize_pem(private_key_pem).as_bytes())
        .map_err(|e| {
            AuthError::SamlValidation(format!("Failed to load the SP private key: {e}"))
        })?;
    samael::SigningCredentials::new(private_key, certificate).map_err(|e| {
        AuthError::SamlValidation(format!(
            "SP certificate and private key cannot be used together: {e}"
        ))
    })
}

/// Drop indentation and blank lines, which samael's PEM parser refuses but a
/// PEM pasted into a configuration file often has.
#[cfg(feature = "saml")]
fn normalize_pem(pem: &str) -> String {
    pem.lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .collect::<Vec<_>>()
        .join("\n")
}

/// Extract the base64 body of a PEM block, dropping the `-----BEGIN ...-----` /
/// `-----END ...-----` header and footer lines and any surrounding whitespace. Used to
/// embed the SP certificate's base64 DER directly into an `<X509Certificate>` element in
/// the SP metadata.
#[cfg(feature = "saml")]
fn pem_body(pem: &str) -> String {
    let mut body = String::new();
    for line in pem.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with("-----") {
            continue;
        }
        body.push_str(line);
    }
    body
}

#[cfg(feature = "saml")]
impl ResponseValidator {
    /// Bind the SP to the IdP metadata, whose signing certificate(s) every response
    /// must be signed with.
    ///
    /// Fails closed: metadata with no usable signing certificate gives an `Err`, which
    /// is returned for every response, unless `allow_unsigned_assertions` is set.
    fn new(
        sp_config: &samael::SpConfig,
        idp_entity: Option<&samael::EntityDescriptor>,
        allow_unsigned_assertions: bool,
    ) -> std::result::Result<Self, String> {
        use samael::key_info::{KeyInfo, X509Data};
        use samael::metadata::KeyDescriptor;
        use samael::{CertificateParams, ConfigError, KeySpec, SigningCredentials};

        let mut idp_metadata = idp_entity.cloned().ok_or_else(|| {
            "IdP metadata must be provided as XML for response validation; \
             URL-based metadata fetching is not implemented here"
                .to_string()
        })?;

        // When unsigned assertions are explicitly allowed, trust a throwaway key of our
        // own in place of the IdP's: see `sign_unverified_response`.
        let unverified_signer = if allow_unsigned_assertions {
            let signer = SigningCredentials::generate_self_signed(
                KeySpec::EcP256,
                &CertificateParams::new("armature-auth unverified SAML", 3650),
            )
            .map_err(|e| format!("Failed to prepare unsigned SAML validation: {e}"))?;
            let key_descriptor = KeyDescriptor {
                key_use: Some("signing".to_string()),
                key_info: KeyInfo {
                    id: None,
                    x509_data: vec![X509Data {
                        certificates: vec![signer.certificate().to_base64()],
                    }],
                },
                encryption_methods: Vec::new(),
            };
            for descriptor in &mut idp_metadata.idp_sso_descriptors {
                descriptor.key_descriptors = vec![key_descriptor.clone()];
            }
            Some(signer)
        } else {
            None
        };

        let sp = sp_config.with_idp(idp_metadata).map_err(|e| match e {
            ConfigError::MissingIdpSigningCertificates => {
                "IdP metadata contains no signing certificate; refusing to validate a \
                 SAML response without signature verification"
                    .to_string()
            }
            e => format!("Failed to use the IdP metadata for response validation: {e}"),
        })?;

        Ok(Self {
            sp,
            unverified_signer,
        })
    }
}

/// Re-sign a response whose signature is deliberately not checked.
///
/// Only for [`SamlConfig::allow_unsigned_assertions`]. samael validates conditions
/// (issuer, audience, validity window, recipient, `InResponseTo`) only as part of
/// validating a signed response, and has no mode that skips the signature. So the
/// content is signed with a throwaway key that only this provider instance knows and
/// trusts, and then takes the same path as every other response, rather than a second,
/// hand-written copy of those checks.
#[cfg(feature = "saml")]
fn sign_unverified_response(
    saml_response: &str,
    signer: &samael::SigningCredentials,
) -> Result<String> {
    use samael::{Response, SignaturePolicy, ToXml, signature::Signature};

    let invalid = |e: String| AuthError::SamlValidation(format!("Invalid SAML response: {e}"));

    let encoded: String = saml_response.split_ascii_whitespace().collect();
    let bytes = general_purpose::STANDARD
        .decode(encoded)
        .map_err(|e| invalid(e.to_string()))?;
    let xml = String::from_utf8(bytes).map_err(|e| invalid(e.to_string()))?;
    let mut response = Response::from_xml(&xml).map_err(|e| invalid(e.to_string()))?;

    // Whatever signatures it carries are not looked at in this mode.
    if let Some(assertion) = response.assertion.as_mut() {
        assertion.signature = None;
    }
    let algorithm = signer.default_signature_algorithm();
    response.signature = Some(Signature::template_with_encoded_cert(
        &response.id,
        signer.certificate_mime_base64().to_string(),
        algorithm,
        algorithm.digest(),
    ));

    let template = response.to_xml().map_err(|e| invalid(e.to_string()))?;
    samael::sign_xml(&template, signer.private_key(), &SignaturePolicy::default())
        .map_err(|e| invalid(e.to_string()))
}

/// Real SAML response verification (enveloped XML signature + SAML conditions).
///
/// This is the security-critical path: it parses the base64 SAML Response, verifies
/// the enveloped XML digital signature against the IdP signing certificate taken from
/// the configured IdP metadata, and enforces the SAML conditions (issuer, audience,
/// `NotBefore`/`NotOnOrAfter`, subject confirmation, `InResponseTo`) via samael before
/// returning any assertion data. Any failure results in an `Err` — an assertion is never
/// trusted without a verified signature unless `allow_unsigned_assertions` is explicitly
/// set.
///
/// samael's default signature policy applies: SHA-256 or stronger, RSA keys of at least
/// 2048 bits, exclusive canonicalization.
#[cfg(feature = "saml")]
impl SamlServiceProvider {
    /// Returns the assertion and the instant until which its ID must be remembered to
    /// catch a replay (past every `NotOnOrAfter` it could still be accepted under).
    ///
    /// `expected_request_id` is the AuthnRequest the response must answer; `None`
    /// accepts only an unsolicited response, one that names no request at all.
    fn validate_response_verified(
        &self,
        saml_response: &str,
        expected_request_id: Option<&str>,
    ) -> Result<(SamlAssertion, OffsetDateTime)> {
        use samael::ExpectedRequest;

        // 1. Fail closed: with no IdP signing certificate to check against, this is an
        //    error rather than a skipped signature check.
        let validator = self
            .response_validator
            .as_ref()
            .map_err(|e| AuthError::SamlValidation(e.clone()))?;

        // 2. A response to a login this SP started must answer that very AuthnRequest,
        //    also where the deployment allows IdP-initiated SSO: otherwise a response
        //    minted for another login is indistinguishable from the one this browser
        //    asked for.
        let expected = match expected_request_id {
            Some(id) => ExpectedRequest::One(id),
            None => ExpectedRequest::IdpInitiated,
        };

        // 3. Verify the enveloped XML signature and enforce SAML conditions. This is the
        //    single call that closes the SSO bypass: it rejects unsigned, tampered,
        //    expired, wrong-audience and wrong-issuer responses.
        let assertion = match &validator.unverified_signer {
            None => validator.sp.parse_post_response(saml_response, expected),
            Some(signer) => validator
                .sp
                .parse_xml_response(&sign_unverified_response(saml_response, signer)?, expected),
        }
        .map_err(|e| {
            AuthError::SamlValidation(format!(
                "SAML response signature/condition check failed: {e}"
            ))
        })?;

        // samael adds its clock skew to the age it accepts; hold the assertion itself to
        // the tighter limit.
        let issue_instant = from_samael_instant(assertion.issue_instant)?;
        if issue_instant + MAX_ASSERTION_AGE < OffsetDateTime::now_utc() {
            return Err(AuthError::SamlValidation(format!(
                "SAML assertion is too old: it was issued at {}",
                assertion.issue_instant
            )));
        }

        // 4. Extract attributes and enforce required attributes.
        let attributes = extract_saml_attributes(&assertion);
        for required in &self.config.required_attributes {
            if !attributes.contains_key(required) {
                return Err(AuthError::SamlValidation(format!(
                    "Required SAML attribute '{required}' is missing from the assertion"
                )));
            }
        }

        // 5. Build the returned assertion from verified data (real NotOnOrAfter, not now()+1h).
        //    samael passes a blank NameID through; it identifies nobody.
        let name_id = assertion
            .subject_name_id()
            .filter(|name_id| !name_id.trim().is_empty())
            .ok_or_else(|| {
                AuthError::SamlValidation("SAML assertion is missing a NameID".to_string())
            })?
            .to_string();

        let not_on_or_after = assertion
            .conditions
            .as_ref()
            .and_then(|conditions| conditions.not_on_or_after)
            .map(from_samael_instant)
            .transpose()?;

        if assertion.id.is_empty() {
            return Err(AuthError::SamlValidation(
                "SAML assertion is missing its ID".to_string(),
            ));
        }

        let replay_until = from_samael_instant(assertion.replay_until())?;

        Ok((
            SamlAssertion {
                assertion_id: assertion.id.clone(),
                name_id,
                name_id_format: assertion.subject_name_id_format().map(str::to_string),
                session_index: assertion.session_index().map(str::to_string),
                attributes,
                issue_instant,
                not_on_or_after,
            },
            replay_until,
        ))
    }
}

/// Convert an instant from samael's `jiff`-typed API into `time`, which keeps `jiff`
/// out of the public API.
#[cfg(feature = "saml")]
fn from_samael_instant(at: samael::Timestamp) -> Result<OffsetDateTime> {
    OffsetDateTime::from_unix_timestamp_nanos(at.as_nanosecond())
        .map_err(|e| AuthError::SamlValidation(format!("SAML timestamp {at} is out of range: {e}")))
}

/// Collect SAML attributes from a verified assertion into a name -> values map.
///
/// An empty `<AttributeValue/>` counts as no value.
#[cfg(feature = "saml")]
fn extract_saml_attributes(assertion: &samael::Assertion) -> HashMap<String, Vec<String>> {
    let mut attributes: HashMap<String, Vec<String>> = HashMap::new();
    for attribute in assertion.attributes() {
        attributes
            .entry(attribute.name.clone())
            .or_default()
            .extend(
                attribute
                    .values
                    .iter()
                    .filter_map(|v| v.value.clone())
                    .filter(|v| !v.is_empty()),
            );
    }
    attributes
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_saml_config() {
        let config = SamlConfig::new(
            "https://example.com/saml/metadata".to_string(),
            "https://example.com/saml/acs".to_string(),
            IdpMetadata::Xml("<xml></xml>".to_string()),
        )
        .with_sls_url("https://example.com/saml/sls".to_string())
        .allow_unsigned(false);

        assert_eq!(config.entity_id, "https://example.com/saml/metadata");
        assert!(config.sls_url.is_some());
        assert!(!config.allow_unsigned_assertions);
    }

    #[test]
    fn test_contact_info() {
        let contact = ContactInfo {
            contact_type: "technical".to_string(),
            given_name: "John".to_string(),
            surname: "Doe".to_string(),
            email: "john@example.com".to_string(),
        };

        assert_eq!(contact.email, "john@example.com");
    }

    // get_metadata must surface the optionally-configured SP properties
    // (SingleLogoutService, signing KeyDescriptor, ContactPerson) rather than dropping
    // them, so this asserts each configured knob appears in the emitted metadata.
    #[test]
    fn get_metadata_emits_configured_sp_properties() {
        let idp_xml = r#"<md:EntityDescriptor xmlns:md="urn:oasis:names:tc:SAML:2.0:metadata" entityID="https://idp.example.test/metadata">
  <md:IDPSSODescriptor protocolSupportEnumeration="urn:oasis:names:tc:SAML:2.0:protocol"/>
</md:EntityDescriptor>"#;

        let config = SamlConfig::new(
            "https://sp.example.test/metadata".to_string(),
            "https://sp.example.test/acs".to_string(),
            IdpMetadata::Xml(idp_xml.to_string()),
        )
        .with_sls_url("https://sp.example.test/sls".to_string())
        .with_keys(
            "-----BEGIN CERTIFICATE-----\nTUlJQmR1bW15Y2VydA==\n-----END CERTIFICATE-----\n"
                .to_string(),
            "-----BEGIN PRIVATE KEY-----\nTUlJQmR1bW15a2V5\n-----END PRIVATE KEY-----\n"
                .to_string(),
        )
        .with_contact(ContactInfo {
            contact_type: "technical".to_string(),
            given_name: "Jane".to_string(),
            surname: "Ops".to_string(),
            email: "ops@example.test".to_string(),
        });

        let provider = SamlServiceProvider::new("sp".to_string(), config).expect("provider build");
        let metadata = provider.get_metadata().expect("metadata generation");

        assert!(
            metadata.contains("SingleLogoutService"),
            "metadata should contain SingleLogoutService: {metadata}"
        );
        assert!(
            metadata.contains("https://sp.example.test/sls"),
            "SLS Location should be emitted: {metadata}"
        );
        assert!(
            metadata.contains("KeyDescriptor"),
            "metadata should contain a signing KeyDescriptor: {metadata}"
        );
        assert!(
            metadata.contains("TUlJQmR1bW15Y2VydA=="),
            "SP certificate body should be embedded: {metadata}"
        );
        assert!(
            metadata.contains("ContactPerson"),
            "metadata should contain ContactPerson: {metadata}"
        );
        assert!(
            metadata.contains("ops@example.test"),
            "contact email should be emitted: {metadata}"
        );
    }
}

/// Security tests for real SAML signature + condition verification (closes SSO bypass).
///
/// Fixtures are minted at runtime: a fresh RSA key/cert acts as the IdP, we build a SAML
/// Response, set its validity windows, and sign it with that key.
/// The matching certificate is embedded in the IdP metadata handed to the validator, so
/// no brittle external fixtures are needed and every reject-case is exercised end to end.
#[cfg(all(test, feature = "saml"))]
mod saml_verification_tests {
    use super::*;
    use base64::engine::general_purpose;
    use samael::idp::{IdentityProvider, ResponseAttribute, ResponseSigning};
    use samael::{
        AuthnResponseParams, CertificateParams, KeySpec, SignaturePolicy, SignedDuration,
        SigningCredentials, Timestamp, ToXml, sign_xml,
    };
    use std::sync::LazyLock;

    const IDP_ENTITY_ID: &str = "https://idp.example.test/metadata";
    const SP_ENTITY_ID: &str = "https://sp.example.test/metadata";
    const ACS_URL: &str = "https://sp.example.test/saml/acs";
    const NAME_ID: &str = "user@example.test";
    /// `InResponseTo` carried by every minted fixture response, unless it is unsolicited.
    const REQUEST_ID: &str = "_test_request_id";

    /// The IdP's key and certificate. Shared by the tests of one run, because making an
    /// RSA key is slow in an unoptimised build.
    static IDP_CREDENTIALS: LazyLock<SigningCredentials> = LazyLock::new(new_idp_credentials);

    fn new_idp_credentials() -> SigningCredentials {
        SigningCredentials::generate_self_signed(
            KeySpec::Rsa2048,
            &CertificateParams::new(IDP_ENTITY_ID, 3650),
        )
        .expect("failed to mint IdP key and certificate")
    }

    /// Options controlling how a fixture Response is minted.
    struct MintOptions {
        issuer: String,
        audience: String,
        name_id: String,
        /// `None` mints an unsolicited (IdP-initiated) response.
        in_response_to: Option<String>,
        /// How long ago the response and its assertion were issued.
        age: SignedDuration,
        conditions_not_on_or_after: Timestamp,
        subject_not_on_or_after: Timestamp,
        /// When false, produce a genuinely unsigned Response (no signature at all).
        sign: bool,
        /// Which element the signature covers, when there is one.
        signing: ResponseSigning,
        /// The key that signs; the metadata always names [`IDP_CREDENTIALS`].
        signer: SigningCredentials,
    }

    impl Default for MintOptions {
        fn default() -> Self {
            let future = Timestamp::now() + SignedDuration::from_hours(1);
            Self {
                issuer: IDP_ENTITY_ID.to_string(),
                audience: SP_ENTITY_ID.to_string(),
                name_id: NAME_ID.to_string(),
                in_response_to: Some(REQUEST_ID.to_string()),
                age: SignedDuration::ZERO,
                conditions_not_on_or_after: future,
                subject_not_on_or_after: future,
                sign: true,
                signing: ResponseSigning::Response,
                signer: IDP_CREDENTIALS.clone(),
            }
        }
    }

    /// A minted fixture: the base64-encoded SAML Response plus the IdP metadata XML
    /// (containing the signing certificate) that a validator must be configured with.
    struct Fixture {
        response_b64: String,
        idp_metadata_xml: String,
    }

    fn mint(opts: MintOptions) -> Fixture {
        const BASIC: &str = "urn:oasis:names:tc:SAML:2.0:attrname-format:basic";
        let attrs = [
            ResponseAttribute::new("email", NAME_ID).with_format(BASIC),
            ResponseAttribute::new("role", "admin").with_format(BASIC),
        ];
        let mut params = AuthnResponseParams::new(&opts.issuer, &opts.audience, ACS_URL, NAME_ID)
            .attributes(&attrs)
            .signing(opts.signing);
        if let Some(request_id) = &opts.in_response_to {
            params = params.in_response_to(request_id);
        }

        let mut response = IdentityProvider::new(opts.signer.clone())
            .build_response_template_at(&params, Timestamp::now() - opts.age)
            .expect("failed to build Response template");

        // Set the validity windows on the assertion before signing so that the signature
        // covers them. The window opens before it closes also for an expired one, so that
        // it is refused for being over and not for being malformed.
        let assertion = response.assertion.as_mut().expect("template assertion");
        let conditions = assertion.conditions.as_mut().expect("template conditions");
        conditions.not_before = Some(
            Timestamp::now().min(opts.conditions_not_on_or_after) - SignedDuration::from_mins(5),
        );
        conditions.not_on_or_after = Some(opts.conditions_not_on_or_after);
        let subject = assertion.subject.as_mut().expect("template subject");
        subject.name_id.as_mut().expect("template NameID").value = opts.name_id;
        for confirmation in &mut subject.subject_confirmations {
            confirmation
                .subject_confirmation_data
                .as_mut()
                .expect("template confirmation data")
                .not_on_or_after = Some(opts.subject_not_on_or_after);
        }

        if !opts.sign {
            // Genuinely unsigned: drop the signature templates entirely.
            assertion.signature = None;
            response.signature = None;
        }

        let unsigned_xml = response.to_xml().expect("failed to serialize Response");
        let response_xml = if opts.sign {
            sign_xml(
                &unsigned_xml,
                opts.signer.private_key(),
                &SignaturePolicy::default(),
            )
            .expect("failed to sign Response")
        } else {
            unsigned_xml
        };

        let cert_b64 = IDP_CREDENTIALS.certificate().to_base64();
        let idp_metadata_xml = format!(
            r#"<md:EntityDescriptor xmlns:md="urn:oasis:names:tc:SAML:2.0:metadata" entityID="{IDP_ENTITY_ID}">
  <md:IDPSSODescriptor protocolSupportEnumeration="urn:oasis:names:tc:SAML:2.0:protocol">
    <md:KeyDescriptor use="signing">
      <ds:KeyInfo xmlns:ds="http://www.w3.org/2000/09/xmldsig#">
        <ds:X509Data>
          <ds:X509Certificate>{cert_b64}</ds:X509Certificate>
        </ds:X509Data>
      </ds:KeyInfo>
    </md:KeyDescriptor>
  </md:IDPSSODescriptor>
</md:EntityDescriptor>"#
        );

        Fixture {
            response_b64: general_purpose::STANDARD.encode(response_xml.as_bytes()),
            idp_metadata_xml,
        }
    }

    fn provider_from(idp_metadata_xml: &str, allow_unsigned: bool) -> SamlServiceProvider {
        let config = SamlConfig::new(
            SP_ENTITY_ID.to_string(),
            ACS_URL.to_string(),
            IdpMetadata::Xml(idp_metadata_xml.to_string()),
        )
        .allow_unsigned(allow_unsigned)
        .with_required_attributes(vec!["email".to_string()]);
        SamlServiceProvider::new("test-idp".to_string(), config).expect("provider build failed")
    }

    async fn validate(fixture: &Fixture, allow_unsigned: bool) -> Result<SamlAssertion> {
        let provider = provider_from(&fixture.idp_metadata_xml, allow_unsigned);
        // Correlated validation is the supported path: the SP knows which
        // AuthnRequest it issued, so the response must answer that one.
        provider
            .validate_response(&fixture.response_b64, REQUEST_ID, None, None)
            .await
    }

    // (a) A validly-signed response is accepted, and the returned NameID, attributes and
    //     expiry match what was minted.
    #[tokio::test]
    async fn valid_signed_response_is_accepted() {
        let expiry = Timestamp::now() + SignedDuration::from_hours(2);
        let fixture = mint(MintOptions {
            conditions_not_on_or_after: expiry,
            ..Default::default()
        });

        let assertion = validate(&fixture, false)
            .await
            .expect("validly-signed response must be accepted");

        assert_eq!(assertion.name_id, NAME_ID);
        assert_eq!(
            assertion.attributes.get("email"),
            Some(&vec![NAME_ID.to_string()])
        );
        assert_eq!(
            assertion.attributes.get("role"),
            Some(&vec!["admin".to_string()])
        );
        // The real NotOnOrAfter from the assertion is returned (not now()+1h).
        let returned = assertion.not_on_or_after.expect("expiry should be present");
        assert!((returned.unix_timestamp() - expiry.as_second()).abs() < 2);
        assert!(returned.offset().is_utc());
    }

    // (b) An unsigned response with allow_unsigned_assertions=false is rejected.
    #[tokio::test]
    async fn unsigned_response_is_rejected_when_signatures_required() {
        let fixture = mint(MintOptions {
            sign: false,
            ..Default::default()
        });
        let err = validate(&fixture, false)
            .await
            .expect_err("unsigned response must be rejected");
        assert!(matches!(err, AuthError::SamlValidation(_)), "got {err:?}");
    }

    // (c) A response whose signed content was tampered after signing is rejected.
    #[tokio::test]
    async fn tampered_response_is_rejected() {
        let fixture = mint(MintOptions::default());
        // Decode, swap the signed NameID for an attacker identity, re-encode: the
        // enveloped signature no longer matches the (now altered) signed content.
        let xml = String::from_utf8(
            general_purpose::STANDARD
                .decode(&fixture.response_b64)
                .unwrap(),
        )
        .unwrap();
        assert!(xml.contains(NAME_ID), "fixture should contain the NameID");
        let tampered = xml.replace(NAME_ID, "attacker@evil.test");
        let tampered_fixture = Fixture {
            response_b64: general_purpose::STANDARD.encode(tampered.as_bytes()),
            idp_metadata_xml: fixture.idp_metadata_xml,
        };

        let err = validate(&tampered_fixture, false)
            .await
            .expect_err("tampered response must be rejected");
        assert!(matches!(err, AuthError::SamlValidation(_)), "got {err:?}");
    }

    // (d) A response whose NotOnOrAfter has already passed is rejected.
    #[tokio::test]
    async fn expired_response_is_rejected() {
        let past = Timestamp::now() - SignedDuration::from_hours(1);
        let fixture = mint(MintOptions {
            conditions_not_on_or_after: past,
            subject_not_on_or_after: past,
            ..Default::default()
        });
        let err = validate(&fixture, false)
            .await
            .expect_err("expired response must be rejected");
        assert!(matches!(err, AuthError::SamlValidation(_)), "got {err:?}");
        assert!(err.to_string().contains("expired"), "got {err}");
    }

    // (e1) A response addressed to the wrong audience is rejected.
    #[tokio::test]
    async fn wrong_audience_is_rejected() {
        let fixture = mint(MintOptions {
            audience: "https://attacker.example.test/metadata".to_string(),
            ..Default::default()
        });
        let err = validate(&fixture, false)
            .await
            .expect_err("wrong-audience response must be rejected");
        assert!(matches!(err, AuthError::SamlValidation(_)), "got {err:?}");
    }

    // (e2) A response from the wrong issuer is rejected.
    #[tokio::test]
    async fn wrong_issuer_is_rejected() {
        let fixture = mint(MintOptions {
            issuer: "https://attacker.example.test/metadata".to_string(),
            ..Default::default()
        });
        let err = validate(&fixture, false)
            .await
            .expect_err("wrong-issuer response must be rejected");
        assert!(matches!(err, AuthError::SamlValidation(_)), "got {err:?}");
    }

    // Guard: signatures required but the IdP metadata has no signing certificate -> refuse.
    #[tokio::test]
    async fn missing_idp_cert_is_rejected_when_signatures_required() {
        let metadata = format!(
            r#"<md:EntityDescriptor xmlns:md="urn:oasis:names:tc:SAML:2.0:metadata" entityID="{IDP_ENTITY_ID}">
  <md:IDPSSODescriptor protocolSupportEnumeration="urn:oasis:names:tc:SAML:2.0:protocol"/>
</md:EntityDescriptor>"#
        );
        let fixture = mint(MintOptions::default());
        let provider = provider_from(&metadata, false);
        let err = provider
            .validate_response(&fixture.response_b64, REQUEST_ID, None, None)
            .await
            .expect_err("must refuse when no signing cert is configured");
        assert!(matches!(err, AuthError::SamlValidation(_)), "got {err:?}");
    }

    // A missing required attribute is rejected even for an otherwise-valid signed response.
    #[tokio::test]
    async fn missing_required_attribute_is_rejected() {
        let fixture = mint(MintOptions::default());
        let config = SamlConfig::new(
            SP_ENTITY_ID.to_string(),
            ACS_URL.to_string(),
            IdpMetadata::Xml(fixture.idp_metadata_xml.clone()),
        )
        .with_required_attributes(vec!["department".to_string()]);
        let provider =
            SamlServiceProvider::new("test-idp".to_string(), config).expect("provider build");
        let err = provider
            .validate_response(&fixture.response_b64, REQUEST_ID, None, None)
            .await
            .expect_err("missing required attribute must be rejected");
        assert!(matches!(err, AuthError::SamlValidation(_)), "got {err:?}");
    }

    // A response answering a *different* AuthnRequest must be rejected: this is
    // what stops an attacker's assertion from completing SSO in a victim's
    // browser.
    #[tokio::test]
    async fn response_for_another_request_id_is_rejected() {
        let fixture = mint(MintOptions::default());
        let provider = provider_from(&fixture.idp_metadata_xml, false);
        let err = provider
            .validate_response(&fixture.response_b64, "_some_other_request", None, None)
            .await
            .expect_err("InResponseTo must be correlated with the issued AuthnRequest");
        assert!(matches!(err, AuthError::SamlValidation(_)), "got {err:?}");
    }

    // Unsolicited responses are refused unless the deployment opted in.
    #[tokio::test]
    async fn unsolicited_response_is_rejected_by_default() {
        let fixture = mint(MintOptions {
            in_response_to: None,
            ..Default::default()
        });
        let provider = provider_from(&fixture.idp_metadata_xml, false);
        assert!(!provider.config.allow_idp_initiated);

        let err = provider
            .validate_unsolicited_response(&fixture.response_b64)
            .await
            .expect_err("IdP-initiated SSO must be opt-in");
        assert!(matches!(err, AuthError::SamlValidation(_)), "got {err:?}");

        // Nor does it pass for the answer to a login this SP started.
        let err = provider
            .validate_response(&fixture.response_b64, REQUEST_ID, None, None)
            .await
            .expect_err("a response without InResponseTo must not complete a started login");
        assert!(matches!(err, AuthError::SamlValidation(_)), "got {err:?}");
    }

    fn idp_initiated_provider(fixture: &Fixture) -> SamlServiceProvider {
        let config = SamlConfig::new(
            SP_ENTITY_ID.to_string(),
            ACS_URL.to_string(),
            IdpMetadata::Xml(fixture.idp_metadata_xml.clone()),
        )
        .allow_idp_initiated(true)
        .with_required_attributes(vec!["email".to_string()]);
        SamlServiceProvider::new("test-idp".to_string(), config).expect("provider build")
    }

    // ...and accepted once it is, so the opt-in is a real switch.
    #[tokio::test]
    async fn unsolicited_response_is_accepted_when_opted_in() {
        let fixture = mint(MintOptions {
            in_response_to: None,
            ..Default::default()
        });

        idp_initiated_provider(&fixture)
            .validate_unsolicited_response(&fixture.response_b64)
            .await
            .expect("opted-in IdP-initiated SSO must be accepted");
    }

    // Opting in to unsolicited responses must not switch the correlation off: a response
    // that names an AuthnRequest is still only good for that one.
    #[tokio::test]
    async fn idp_initiated_opt_in_keeps_request_correlation() {
        let fixture = mint(MintOptions::default());
        let provider = idp_initiated_provider(&fixture);

        let err = provider
            .validate_unsolicited_response(&fixture.response_b64)
            .await
            .expect_err("a response that answers a request is not unsolicited");
        assert!(matches!(err, AuthError::SamlValidation(_)), "got {err:?}");

        let err = provider
            .validate_response(&fixture.response_b64, "_some_other_request", None, None)
            .await
            .expect_err("InResponseTo must be correlated with the issued AuthnRequest");
        assert!(matches!(err, AuthError::SamlValidation(_)), "got {err:?}");

        provider
            .validate_response(&fixture.response_b64, REQUEST_ID, None, None)
            .await
            .expect("the answer to the issued AuthnRequest is accepted");
    }

    // Many IdPs sign the assertion and not the response around it.
    #[tokio::test]
    async fn signed_assertion_in_unsigned_response_is_accepted() {
        let fixture = mint(MintOptions {
            signing: ResponseSigning::Assertion,
            ..Default::default()
        });
        let assertion = validate(&fixture, false)
            .await
            .expect("a signed assertion must be accepted");
        assert_eq!(assertion.name_id, NAME_ID);
    }

    // A valid signature by a key the IdP metadata does not name is worth nothing.
    #[tokio::test]
    async fn response_signed_by_another_key_is_rejected() {
        let fixture = mint(MintOptions {
            signer: new_idp_credentials(),
            ..Default::default()
        });
        let err = validate(&fixture, false)
            .await
            .expect_err("a foreign signature must be rejected");
        assert!(matches!(err, AuthError::SamlValidation(_)), "got {err:?}");
    }

    // An assertion must be presented soon after it was issued, even within its own
    // validity window.
    #[tokio::test]
    async fn stale_assertion_is_rejected() {
        let fixture = mint(MintOptions {
            age: SignedDuration::from_secs(120),
            ..Default::default()
        });
        let err = validate(&fixture, false)
            .await
            .expect_err("a two-minute-old assertion must be rejected");
        assert!(matches!(err, AuthError::SamlValidation(_)), "got {err:?}");
        assert!(err.to_string().contains("too old"), "got {err}");
    }

    // A blank NameID identifies nobody and must not become a user key.
    #[tokio::test]
    async fn blank_name_id_is_rejected() {
        let fixture = mint(MintOptions {
            name_id: " ".to_string(),
            ..Default::default()
        });
        let err = validate(&fixture, false)
            .await
            .expect_err("a blank NameID must be rejected");
        assert!(matches!(err, AuthError::SamlValidation(_)), "got {err:?}");
        assert!(err.to_string().contains("NameID"), "got {err}");
    }

    // `allow_unsigned_assertions` drops the signature check and nothing else.
    #[tokio::test]
    async fn unsigned_response_is_accepted_only_when_allowed_and_otherwise_valid() {
        let unsigned = || MintOptions {
            sign: false,
            ..Default::default()
        };

        let assertion = validate(&mint(unsigned()), true)
            .await
            .expect("an unsigned response must be accepted when allowed");
        assert_eq!(assertion.name_id, NAME_ID);
        assert_eq!(
            assertion.attributes.get("role"),
            Some(&vec!["admin".to_string()])
        );

        let past = Timestamp::now() - SignedDuration::from_hours(1);
        let other = "https://attacker.example.test/metadata".to_string();
        for (what, opts) in [
            (
                "expired",
                MintOptions {
                    conditions_not_on_or_after: past,
                    subject_not_on_or_after: past,
                    ..unsigned()
                },
            ),
            (
                "stale",
                MintOptions {
                    age: SignedDuration::from_secs(120),
                    ..unsigned()
                },
            ),
            (
                "wrong audience",
                MintOptions {
                    audience: other.clone(),
                    ..unsigned()
                },
            ),
            (
                "wrong issuer",
                MintOptions {
                    issuer: other,
                    ..unsigned()
                },
            ),
            (
                "wrong request",
                MintOptions {
                    in_response_to: Some("_some_other_request".to_string()),
                    ..unsigned()
                },
            ),
            (
                "unsolicited",
                MintOptions {
                    in_response_to: None,
                    ..unsigned()
                },
            ),
        ] {
            let err = validate(&mint(opts), true)
                .await
                .expect_err("conditions must hold for unsigned responses too");
            assert!(
                matches!(err, AuthError::SamlValidation(_)),
                "{what}: got {err:?}"
            );
        }
    }

    // RelayState is generated per login; if it is being used it must come back
    // unchanged, otherwise the response belongs to some other flow.
    #[tokio::test]
    async fn mismatched_relay_state_is_rejected() {
        let fixture = mint(MintOptions::default());
        let provider = provider_from(&fixture.idp_metadata_xml, false);

        let err = provider
            .validate_response(
                &fixture.response_b64,
                REQUEST_ID,
                Some("issued-relay-state"),
                Some("attacker-relay-state"),
            )
            .await
            .expect_err("a mismatched RelayState must be rejected");
        assert!(matches!(err, AuthError::SamlValidation(_)), "got {err:?}");

        let err = provider
            .validate_response(
                &fixture.response_b64,
                REQUEST_ID,
                Some("issued-relay-state"),
                None,
            )
            .await
            .expect_err("a missing RelayState must be rejected when one was issued");
        assert!(matches!(err, AuthError::SamlValidation(_)), "got {err:?}");

        provider
            .validate_response(
                &fixture.response_b64,
                REQUEST_ID,
                Some("issued-relay-state"),
                Some("issued-relay-state"),
            )
            .await
            .expect("a matching RelayState must pass");
    }

    // M17: an accepted assertion cannot be presented a second time.
    #[tokio::test]
    async fn replayed_assertion_is_rejected() {
        let fixture = mint(MintOptions::default());
        let provider = provider_from(&fixture.idp_metadata_xml, false);

        let first = provider
            .validate_response(&fixture.response_b64, REQUEST_ID, None, None)
            .await
            .expect("first use is accepted");
        assert!(!first.assertion_id.is_empty());

        let err = provider
            .validate_response(&fixture.response_b64, REQUEST_ID, None, None)
            .await
            .expect_err("second use of the same assertion must be rejected");
        assert!(matches!(err, AuthError::SamlValidation(_)), "got {err:?}");
    }

    // The replay cache is shared through the trait object: a second provider
    // instance using the same cache also rejects the replay.
    #[tokio::test]
    async fn replay_cache_is_pluggable_and_shared() {
        let fixture = mint(MintOptions::default());
        let cache: Arc<dyn AssertionReplayCache> = Arc::new(InMemoryReplayCache::new());
        let a = provider_from(&fixture.idp_metadata_xml, false).with_replay_cache(cache.clone());
        let b = provider_from(&fixture.idp_metadata_xml, false).with_replay_cache(cache);

        a.validate_response(&fixture.response_b64, REQUEST_ID, None, None)
            .await
            .expect("first use is accepted");
        assert!(
            b.validate_response(&fixture.response_b64, REQUEST_ID, None, None)
                .await
                .is_err()
        );
    }

    #[tokio::test]
    async fn in_memory_replay_cache_expires_and_prunes() {
        let cache = InMemoryReplayCache::new();
        let past = OffsetDateTime::now_utc() - time::Duration::seconds(1);
        let future = OffsetDateTime::now_utc() + time::Duration::hours(1);

        assert!(cache.check_and_insert("a", future).await.unwrap());
        assert!(!cache.check_and_insert("a", future).await.unwrap());

        // An entry whose assertion already expired no longer blocks (the
        // assertion itself is rejected by validation by then) and is pruned.
        assert!(cache.check_and_insert("old", past).await.unwrap());
        cache.prune_expired();
        assert_eq!(cache.len(), 1);
        assert!(cache.check_and_insert("old", future).await.unwrap());
    }

    #[test]
    fn saml_config_debug_redacts_private_key() {
        let config = SamlConfig::new(
            SP_ENTITY_ID.to_string(),
            ACS_URL.to_string(),
            IdpMetadata::Xml("<x/>".to_string()),
        )
        .with_keys(
            "CERT-PEM".to_string(),
            "PRIVATE-KEY-PEM-MATERIAL".to_string(),
        );
        let debug = format!("{config:?}");
        assert!(!debug.contains("PRIVATE-KEY-PEM-MATERIAL"), "{debug}");
        assert!(debug.contains("<redacted>"));
        assert!(debug.contains("CERT-PEM"));
    }
}

/// Tests for `create_auth_request`: the redirect must point at the IdP's real
/// SingleSignOnService endpoint (resolved from the configured IdP metadata), never a
/// hardcoded placeholder, and the AuthnRequest must be signed when SP credentials are set.
#[cfg(all(test, feature = "saml"))]
mod saml_auth_request_tests {
    use super::*;
    use base64::engine::general_purpose;
    use samael::{
        CertificateParams, KeySpec, SignaturePolicy, SigningCredentials, verify_and_extract_signed,
    };

    const SP_ENTITY_ID: &str = "https://sp.example.test/metadata";
    const ACS_URL: &str = "https://sp.example.test/saml/acs";
    const IDP_ENTITY_ID: &str = "https://idp.example.test/metadata";
    const IDP_SSO_REDIRECT_URL: &str = "https://idp.example.test/sso/redirect";
    const IDP_SSO_POST_URL: &str = "https://idp.example.test/sso/post";

    fn idp_metadata_xml() -> String {
        format!(
            r#"<md:EntityDescriptor xmlns:md="urn:oasis:names:tc:SAML:2.0:metadata" entityID="{IDP_ENTITY_ID}">
  <md:IDPSSODescriptor protocolSupportEnumeration="urn:oasis:names:tc:SAML:2.0:protocol">
    <md:SingleSignOnService Binding="urn:oasis:names:tc:SAML:2.0:bindings:HTTP-Redirect" Location="{IDP_SSO_REDIRECT_URL}"/>
    <md:SingleSignOnService Binding="urn:oasis:names:tc:SAML:2.0:bindings:HTTP-POST" Location="{IDP_SSO_POST_URL}"/>
  </md:IDPSSODescriptor>
</md:EntityDescriptor>"#
        )
    }

    fn der_to_pem(der: &[u8], label: &str) -> String {
        let b64 = general_purpose::STANDARD.encode(der);
        let mut pem = format!("-----BEGIN {label}-----\n");
        for chunk in b64.as_bytes().chunks(64) {
            pem.push_str(std::str::from_utf8(chunk).unwrap());
            pem.push('\n');
        }
        pem.push_str(&format!("-----END {label}-----\n"));
        pem
    }

    // (a) The generated redirect points at the IdP's metadata SSO endpoint (HTTP-Redirect
    //     preferred), not a hardcoded `idp.example.com` placeholder.
    #[test]
    fn redirect_url_resolves_from_idp_metadata() {
        let config = SamlConfig::new(
            SP_ENTITY_ID.to_string(),
            ACS_URL.to_string(),
            IdpMetadata::Xml(idp_metadata_xml()),
        );
        let provider =
            SamlServiceProvider::new("test-idp".to_string(), config).expect("provider build");

        let auth_request = provider
            .create_auth_request()
            .expect("auth request generation should succeed");

        assert_eq!(auth_request.redirect_url, IDP_SSO_REDIRECT_URL);
        assert_ne!(auth_request.redirect_url, "https://idp.example.com/sso");

        let decoded = String::from_utf8(
            general_purpose::STANDARD
                .decode(&auth_request.saml_request)
                .expect("saml_request should be valid base64"),
        )
        .expect("decoded AuthnRequest should be valid UTF-8");

        assert!(decoded.contains("AuthnRequest"));
        assert!(decoded.contains(SP_ENTITY_ID), "issuer should be entity_id");
        assert!(
            decoded.contains(ACS_URL),
            "AssertionConsumerServiceURL should be acs_url"
        );
    }

    // (b) Falls back to the HTTP-POST SSO binding when no HTTP-Redirect binding is present.
    #[test]
    fn redirect_url_falls_back_to_post_binding() {
        let metadata = format!(
            r#"<md:EntityDescriptor xmlns:md="urn:oasis:names:tc:SAML:2.0:metadata" entityID="{IDP_ENTITY_ID}">
  <md:IDPSSODescriptor protocolSupportEnumeration="urn:oasis:names:tc:SAML:2.0:protocol">
    <md:SingleSignOnService Binding="urn:oasis:names:tc:SAML:2.0:bindings:HTTP-POST" Location="{IDP_SSO_POST_URL}"/>
  </md:IDPSSODescriptor>
</md:EntityDescriptor>"#
        );
        let config = SamlConfig::new(
            SP_ENTITY_ID.to_string(),
            ACS_URL.to_string(),
            IdpMetadata::Xml(metadata),
        );
        let provider =
            SamlServiceProvider::new("test-idp".to_string(), config).expect("provider build");

        let auth_request = provider
            .create_auth_request()
            .expect("auth request generation should succeed");

        assert_eq!(auth_request.redirect_url, IDP_SSO_POST_URL);
    }

    // (c) Missing SSO endpoint in metadata is a clear error, not a silent placeholder.
    #[test]
    fn missing_sso_endpoint_is_rejected() {
        let metadata = format!(
            r#"<md:EntityDescriptor xmlns:md="urn:oasis:names:tc:SAML:2.0:metadata" entityID="{IDP_ENTITY_ID}">
  <md:IDPSSODescriptor protocolSupportEnumeration="urn:oasis:names:tc:SAML:2.0:protocol"/>
</md:EntityDescriptor>"#
        );
        let config = SamlConfig::new(
            SP_ENTITY_ID.to_string(),
            ACS_URL.to_string(),
            IdpMetadata::Xml(metadata),
        );
        let provider =
            SamlServiceProvider::new("test-idp".to_string(), config).expect("provider build");

        let err = provider
            .create_auth_request()
            .expect_err("missing SSO endpoint must be rejected");
        assert!(matches!(err, AuthError::SamlValidation(_)), "got {err:?}");
    }

    // (d) When SP certificate + private key are configured, the AuthnRequest is signed
    //     (an enveloped <Signature> is present in the decoded request XML).
    #[test]
    fn auth_request_is_signed_when_sp_keys_configured() {
        let credentials = SigningCredentials::generate_self_signed(
            KeySpec::Rsa2048,
            &CertificateParams::new(SP_ENTITY_ID, 3650),
        )
        .expect("failed to mint SP key and certificate");
        let certificate = credentials.certificate();
        let cert_pem = der_to_pem(certificate.as_der(), "CERTIFICATE");
        let pkcs8 = credentials
            .private_key()
            .to_pkcs8_der()
            .expect("failed to export SP private key");
        let pkcs8: &[u8] = pkcs8.as_ref();

        for (what, private_key_pem) in [
            ("PKCS#8", der_to_pem(pkcs8, "PRIVATE KEY")),
            // An RSA PKCS#8 key is a 26-byte header (at this key size) and the PKCS#1 key.
            ("PKCS#1", der_to_pem(&pkcs8[26..], "RSA PRIVATE KEY")),
            // As pasted into an indented configuration file.
            (
                "indented",
                der_to_pem(pkcs8, "PRIVATE KEY").replace('\n', "\n    "),
            ),
        ] {
            let config = SamlConfig::new(
                SP_ENTITY_ID.to_string(),
                ACS_URL.to_string(),
                IdpMetadata::Xml(idp_metadata_xml()),
            )
            .with_keys(cert_pem.clone(), private_key_pem);
            let provider =
                SamlServiceProvider::new("test-idp".to_string(), config).expect("provider build");

            let auth_request = provider
                .create_auth_request()
                .unwrap_or_else(|e| panic!("{what}: signed auth request generation failed: {e}"));

            let decoded = String::from_utf8(
                general_purpose::STANDARD
                    .decode(&auth_request.saml_request)
                    .expect("saml_request should be valid base64"),
            )
            .expect("decoded AuthnRequest should be valid UTF-8");

            assert!(
                decoded.contains("Signature"),
                "{what}: signed AuthnRequest should contain an enveloped Signature element: {decoded}"
            );
            verify_and_extract_signed(
                &decoded,
                std::slice::from_ref(certificate),
                &SignaturePolicy::default(),
            )
            .unwrap_or_else(|e| panic!("{what}: the IdP must be able to verify the request: {e}"));
        }
    }

    // A certificate for another key would only produce requests the IdP refuses.
    #[test]
    fn mismatched_sp_certificate_and_key_are_rejected() {
        let mint = || {
            SigningCredentials::generate_self_signed(
                KeySpec::EcP256,
                &CertificateParams::new(SP_ENTITY_ID, 3650),
            )
            .expect("failed to mint SP key and certificate")
        };
        let other_key = mint()
            .private_key()
            .to_pkcs8_der()
            .expect("failed to export SP private key");
        let config = SamlConfig::new(
            SP_ENTITY_ID.to_string(),
            ACS_URL.to_string(),
            IdpMetadata::Xml(idp_metadata_xml()),
        )
        .with_keys(
            der_to_pem(mint().certificate().as_der(), "CERTIFICATE"),
            der_to_pem(other_key.as_ref(), "PRIVATE KEY"),
        );
        let provider =
            SamlServiceProvider::new("test-idp".to_string(), config).expect("provider build");

        let err = provider
            .create_auth_request()
            .expect_err("a certificate for another key must be rejected");
        assert!(matches!(err, AuthError::SamlValidation(_)), "got {err:?}");
    }

    // (e) Without SP credentials configured, the request is produced unsigned (no dead
    //     config path silently required).
    #[test]
    fn auth_request_is_unsigned_without_sp_keys() {
        let config = SamlConfig::new(
            SP_ENTITY_ID.to_string(),
            ACS_URL.to_string(),
            IdpMetadata::Xml(idp_metadata_xml()),
        );
        let provider =
            SamlServiceProvider::new("test-idp".to_string(), config).expect("provider build");

        let auth_request = provider
            .create_auth_request()
            .expect("auth request generation should succeed");

        let decoded = String::from_utf8(
            general_purpose::STANDARD
                .decode(&auth_request.saml_request)
                .expect("saml_request should be valid base64"),
        )
        .expect("decoded AuthnRequest should be valid UTF-8");

        assert!(!decoded.contains("Signature"));
    }
}
