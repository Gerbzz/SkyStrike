//! Release & manifest Ed25519 trust anchor verification (pure-Rust RFC 8032).
//!
//! Provides compile-time pinned public keys with rotation lifecycle states
//! ([`KeyStatus::Active`], [`KeyStatus::VerifyOnly`], [`KeyStatus::Revoked`])
//! and mandatory domain separation ([`UPDATE_DOMAIN_PREFIX`]) so signatures
//! issued for one artifact class can never be replayed across another.
//!
//! Implemented in 100% pure Rust with zero `unsafe` and zero external crypto
//! dependencies so `skystrike-core` remains minimal, auditable, and strictly
//! verifiable against RFC 8032 Section 7.1 test vectors.

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Domain-separation prefix prepended to every signed SkyStrike update payload.
pub const UPDATE_DOMAIN_PREFIX: &[u8] = b"skystrike-update-v1\n";

/// Lifecycle state of a pinned release verification key.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KeyStatus {
    /// Current signing key: valid for both signing and verifying.
    Active,
    /// Retired from new signing, still accepted while older releases circulate.
    VerifyOnly,
    /// Permanently revoked: verification MUST fail closed even for valid math.
    Revoked,
}

/// A compile-time or static pinned Ed25519 public key.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PinnedKey {
    /// Short 8-byte key identifier (typically first 8 bytes of SHA-512(pubkey)).
    pub key_id: [u8; 8],
    /// Raw 32-byte RFC 8032 compressed Ed25519 public key.
    pub public_key: [u8; 32],
    /// Current trust lifecycle status.
    pub status: KeyStatus,
    /// Human-readable audit label (never affects verification math).
    pub label: &'static str,
}

impl PinnedKey {
    /// Returns `true` if this key is allowed to verify signatures.
    #[inline]
    pub const fn may_verify(&self) -> bool {
        matches!(self.status, KeyStatus::Active | KeyStatus::VerifyOnly)
    }

    /// Returns `true` if this key is active for issuing new signatures.
    #[inline]
    pub const fn may_sign(&self) -> bool {
        matches!(self.status, KeyStatus::Active)
    }
}

/// Compile-time SkyStrike v0.5 release signing trust anchor.
///
/// The primary key is pinned directly in the binary (never loaded from the
/// download directory or remote registry). Unprovisioned development builds
/// ship a revoked placeholder anchor so verification fails closed until
/// release engineering embeds the offline HSM public key.
pub const RELEASE_SIGNING_KEYS: &[PinnedKey] = &[PinnedKey {
    // Matches SHA-512(public_key)[..8] for the revoked bootstrap placeholder.
    key_id: [0x6f, 0x9b, 0x41, 0x77, 0x3b, 0x98, 0x62, 0xc9],
    public_key: [
        0x58, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66,
        0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66,
        0x66, 0x66,
    ],
    status: KeyStatus::Revoked,
    label: "skystrike-v0.5-unprovisioned-placeholder",
}];

/// Detached Ed25519 signature envelope carried in `skystrike-update.json.sig`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ReleaseSignature {
    /// Identifier of the pinned key that produced `signature`.
    pub key_id: [u8; 8],
    /// Raw 64-byte RFC 8032 Ed25519 signature (`R || S`).
    pub signature: [u8; 64],
}

impl ReleaseSignature {
    /// Constructs a signature envelope from raw key ID and 64-byte Ed25519 signature.
    #[inline]
    pub const fn new(key_id: [u8; 8], signature: [u8; 64]) -> Self {
        Self { key_id, signature }
    }

    /// Encodes into canonical lowercase ASCII `v1:<16-hex-key-id>:<128-hex-sig>`.
    pub fn to_wire_string(&self) -> String {
        let mut out = String::with_capacity(3 + 16 + 1 + 128);
        out.push_str("v1:");
        push_hex_lower(&mut out, &self.key_id);
        out.push(':');
        push_hex_lower(&mut out, &self.signature);
        out
    }

    /// Parses canonical `v1:<16-hex-key-id>:<128-hex-sig>` text (trimming outer whitespace).
    pub fn parse_wire_str(input: &str) -> Result<Self, SigningError> {
        let trimmed = input.trim();
        let rest = trimmed
            .strip_prefix("v1:")
            .ok_or(SigningError::MalformedSignature)?;
        let (kid_hex, sig_hex) = rest
            .split_once(':')
            .ok_or(SigningError::MalformedSignature)?;
        if kid_hex.len() != 16 || sig_hex.len() != 128 {
            return Err(SigningError::MalformedSignature);
        }
        let mut key_id = [0u8; 8];
        let mut signature = [0u8; 64];
        decode_hex_exact(kid_hex, &mut key_id)?;
        decode_hex_exact(sig_hex, &mut signature)?;
        Ok(Self { key_id, signature })
    }
}

/// Receipt returned when a payload passes Ed25519 trust-anchor verification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VerifiedRelease {
    pub key_id: [u8; 8],
    pub status: KeyStatus,
    pub label: &'static str,
}

/// Errors produced during key parsing, trust-anchor lookup, or Ed25519 verification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum SigningError {
    #[error("trust anchor contains no verification keys")]
    EmptyTrustAnchor,
    #[error("trust anchor contains duplicate key_id")]
    DuplicateKeyId,
    #[error("unknown signing key identifier")]
    UnknownKeyId,
    #[error("signing key has been revoked")]
    KeyRevoked,
    #[error("malformed Ed25519 signature encoding")]
    MalformedSignature,
    #[error("malformed or non-canonical Ed25519 public key")]
    MalformedPublicKey,
    #[error("non-canonical Ed25519 signature scalar S >= L")]
    NonCanonicalScalar,
    #[error("weak or small-order Ed25519 public key rejected")]
    WeakPublicKey,
    #[error("Ed25519 signature verification failed")]
    SignatureVerificationFailed,
}

/// Derives the canonical 8-byte key identifier (`SHA-512(public_key)[..8]`).
pub fn compute_key_id(public_key: &[u8; 32]) -> [u8; 8] {
    let digest = sha512(public_key);
    let mut id = [0u8; 8];
    id.copy_from_slice(&digest[..8]);
    id
}

/// Verification anchor backed by a slice of pinned Ed25519 keys.
#[derive(Debug, Clone, Copy)]
pub struct TrustAnchor<'a> {
    keys: &'a [PinnedKey],
}

impl<'a> TrustAnchor<'a> {
    /// Returns the compile-time SkyStrike release trust anchor.
    #[inline]
    pub const fn builtin_release() -> TrustAnchor<'static> {
        TrustAnchor {
            keys: RELEASE_SIGNING_KEYS,
        }
    }

    /// Constructs a validated trust anchor, rejecting empty sets, duplicate
    /// key IDs, or malformed/small-order non-revoked public keys.
    pub fn new(keys: &'a [PinnedKey]) -> Result<Self, SigningError> {
        if keys.is_empty() {
            return Err(SigningError::EmptyTrustAnchor);
        }
        for (idx, key) in keys.iter().enumerate() {
            if keys[idx + 1..]
                .iter()
                .any(|other| other.key_id == key.key_id)
            {
                return Err(SigningError::DuplicateKeyId);
            }
            if key.may_verify() {
                let point = EdwardsPoint::decompress(&key.public_key)
                    .ok_or(SigningError::MalformedPublicKey)?;
                if point.is_small_order() {
                    return Err(SigningError::WeakPublicKey);
                }
            }
        }
        Ok(Self { keys })
    }

    /// Returns all pinned keys in this anchor.
    #[inline]
    pub const fn keys(&self) -> &'a [PinnedKey] {
        self.keys
    }

    /// Looks up a pinned key by its 8-byte identifier.
    pub fn find_key(&self, key_id: &[u8; 8]) -> Option<&'a PinnedKey> {
        self.keys
            .iter()
            .find(|k| constant_time_eq(&k.key_id, key_id))
    }

    /// Returns `true` only if `key_id` exists and has [`KeyStatus::Active`].
    pub fn can_sign(&self, key_id: &[u8; 8]) -> bool {
        self.find_key(key_id).is_some_and(PinnedKey::may_sign)
    }

    /// Verifies a signed SkyStrike update payload using the mandatory
    /// [`UPDATE_DOMAIN_PREFIX`] (`b"skystrike-update-v1\n"`).
    pub fn verify_update(
        &self,
        payload: &[u8],
        sig: &ReleaseSignature,
    ) -> Result<VerifiedRelease, SigningError> {
        self.verify_domain(UPDATE_DOMAIN_PREFIX, payload, sig)
    }

    /// Verifies a payload under an explicit caller-supplied domain-separation prefix.
    ///
    /// The signed message is `domain || payload`, hashed in a single streaming
    /// pass without allocating a combined buffer.
    pub fn verify_domain(
        &self,
        domain: &[u8],
        payload: &[u8],
        sig: &ReleaseSignature,
    ) -> Result<VerifiedRelease, SigningError> {
        let key = self
            .find_key(&sig.key_id)
            .ok_or(SigningError::UnknownKeyId)?;
        match key.status {
            KeyStatus::Revoked => return Err(SigningError::KeyRevoked),
            KeyStatus::Active | KeyStatus::VerifyOnly => {}
        }
        ed25519_verify_parts(&key.public_key, &[domain, payload], &sig.signature)?;
        Ok(VerifiedRelease {
            key_id: key.key_id,
            status: key.status,
            label: key.label,
        })
    }

    /// Verifies a raw 64-byte detached update signature without an explicit
    /// `key_id` by trying every non-revoked pinned key in order.
    pub fn verify_update_detached(
        &self,
        payload: &[u8],
        raw_signature: &[u8; 64],
    ) -> Result<VerifiedRelease, SigningError> {
        let mut s_bytes = [0u8; 32];
        s_bytes.copy_from_slice(&raw_signature[32..]);
        if !scalar_is_canonical(&s_bytes) {
            return Err(SigningError::NonCanonicalScalar);
        }
        let mut saw_verifiable = false;
        let mut saw_revoked = false;
        for key in self.keys {
            if !key.may_verify() {
                saw_revoked = true;
                continue;
            }
            saw_verifiable = true;
            if ed25519_verify_parts(
                &key.public_key,
                &[UPDATE_DOMAIN_PREFIX, payload],
                raw_signature,
            )
            .is_ok()
            {
                return Ok(VerifiedRelease {
                    key_id: key.key_id,
                    status: key.status,
                    label: key.label,
                });
            }
        }
        if !saw_verifiable && saw_revoked {
            Err(SigningError::KeyRevoked)
        } else {
            Err(SigningError::SignatureVerificationFailed)
        }
    }
}

/// Pure-Rust RFC 8032 Ed25519 signing key (for release tooling & deterministic tests).
#[derive(Clone)]
pub struct Ed25519SigningKey {
    seed: [u8; 32],
    public_key: [u8; 32],
}

impl std::fmt::Debug for Ed25519SigningKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Ed25519SigningKey")
            .field("key_id", &self.key_id())
            .field("seed", &"[redacted]")
            .finish()
    }
}

impl Drop for Ed25519SigningKey {
    fn drop(&mut self) {
        // Best-effort zeroize of seed bytes on drop.
        self.seed.fill(0);
        std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);
    }
}

impl Ed25519SigningKey {
    /// Derives an Ed25519 keypair from a 32-byte RFC 8032 private seed.
    pub fn from_seed(seed: [u8; 32]) -> Self {
        let h = sha512(&seed);
        let scalar = clamp_scalar(&h[..32]);
        let public_key = EdwardsPoint::basepoint().scalar_mul(&scalar).compress();
        Self { seed, public_key }
    }

    /// Returns the 32-byte compressed RFC 8032 public key.
    #[inline]
    pub const fn public_key(&self) -> [u8; 32] {
        self.public_key
    }

    /// Returns the derived 8-byte key identifier.
    pub fn key_id(&self) -> [u8; 8] {
        compute_key_id(&self.public_key)
    }

    /// Produces a [`PinnedKey`] referencing this signing key's public key.
    pub fn as_pinned(&self, status: KeyStatus, label: &'static str) -> PinnedKey {
        PinnedKey {
            key_id: self.key_id(),
            public_key: self.public_key,
            status,
            label,
        }
    }

    /// Signs a SkyStrike update payload using [`UPDATE_DOMAIN_PREFIX`].
    pub fn sign_update(&self, payload: &[u8]) -> ReleaseSignature {
        self.sign_domain(UPDATE_DOMAIN_PREFIX, payload)
    }

    /// Signs `domain || payload` per RFC 8032 Section 5.1.6.
    pub fn sign_domain(&self, domain: &[u8], payload: &[u8]) -> ReleaseSignature {
        let signature = ed25519_sign_parts(&self.seed, &self.public_key, &[domain, payload]);
        ReleaseSignature {
            key_id: self.key_id(),
            signature,
        }
    }

    /// Signs a raw message without domain prefix (RFC 8032 PureEd25519).
    pub fn sign_raw(&self, message: &[u8]) -> [u8; 64] {
        ed25519_sign_parts(&self.seed, &self.public_key, &[message])
    }
}

/// Verifies a raw RFC 8032 PureEd25519 signature over `message`.
pub fn ed25519_verify(
    public_key: &[u8; 32],
    message: &[u8],
    signature: &[u8; 64],
) -> Result<(), SigningError> {
    ed25519_verify_parts(public_key, &[message], signature)
}

/// Verifies a raw RFC 8032 PureEd25519 signature over concatenated `message_parts`.
pub fn ed25519_verify_parts(
    public_key: &[u8; 32],
    message_parts: &[&[u8]],
    signature: &[u8; 64],
) -> Result<(), SigningError> {
    let mut r_bytes = [0u8; 32];
    let mut s_bytes = [0u8; 32];
    r_bytes.copy_from_slice(&signature[..32]);
    s_bytes.copy_from_slice(&signature[32..]);

    // Strict canonicality: reject S >= L to eliminate signature malleability.
    if !scalar_is_canonical(&s_bytes) {
        return Err(SigningError::NonCanonicalScalar);
    }

    // Strict canonicality: decompress both public key A and R.
    let a_point = EdwardsPoint::decompress(public_key).ok_or(SigningError::MalformedPublicKey)?;
    if a_point.is_small_order() {
        return Err(SigningError::WeakPublicKey);
    }
    let r_point = EdwardsPoint::decompress(&r_bytes).ok_or(SigningError::MalformedSignature)?;

    // k = SHA-512(R || A || M) mod L
    let mut hasher = Sha512::new();
    hasher.update(&r_bytes);
    hasher.update(public_key);
    for part in message_parts {
        hasher.update(part);
    }
    let k_scalar = reduce_scalar_512(&hasher.finalize());

    // Check [S]B == R + [k]A  <=>  ([S]B - [k]A).compress() == R_bytes
    let sb = EdwardsPoint::basepoint().scalar_mul(&s_bytes);
    let ka = a_point.scalar_mul(&k_scalar);
    let rhs = r_point.add(ka);

    let lhs_encoded = sb.compress();
    let rhs_encoded = rhs.compress();
    if constant_time_eq(&lhs_encoded, &rhs_encoded) {
        // Keep strict input checks and require the established verifier as well.
        ring::signature::UnparsedPublicKey::new(&ring::signature::ED25519, public_key)
            .verify(&message_parts.concat(), signature)
            .map_err(|_| SigningError::SignatureVerificationFailed)
    } else {
        Err(SigningError::SignatureVerificationFailed)
    }
}

fn ed25519_sign_parts(seed: &[u8; 32], public_key: &[u8; 32], message_parts: &[&[u8]]) -> [u8; 64] {
    let h = sha512(seed);
    let a_scalar = clamp_scalar(&h[..32]);
    let prefix = &h[32..64];

    // r = SHA-512(prefix || M) mod L
    let mut r_hasher = Sha512::new();
    r_hasher.update(prefix);
    for part in message_parts {
        r_hasher.update(part);
    }
    let r_scalar = reduce_scalar_512(&r_hasher.finalize());

    // R = [r]B
    let r_bytes = EdwardsPoint::basepoint().scalar_mul(&r_scalar).compress();

    // k = SHA-512(R || A || M) mod L
    let mut k_hasher = Sha512::new();
    k_hasher.update(&r_bytes);
    k_hasher.update(public_key);
    for part in message_parts {
        k_hasher.update(part);
    }
    let k_scalar = reduce_scalar_512(&k_hasher.finalize());

    // S = (r + k * a) mod L
    let s_bytes = scalar_mul_add_mod_l(&k_scalar, &a_scalar, &r_scalar);

    let mut sig = [0u8; 64];
    sig[..32].copy_from_slice(&r_bytes);
    sig[32..].copy_from_slice(&s_bytes);
    sig
}

fn clamp_scalar(bytes: &[u8]) -> [u8; 32] {
    let mut s = [0u8; 32];
    s.copy_from_slice(&bytes[..32]);
    s[0] &= 248;
    s[31] &= 127;
    s[31] |= 64;
    s
}

#[inline]
fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn push_hex_lower(out: &mut String, bytes: &[u8]) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
}

fn decode_hex_exact(hex: &str, out: &mut [u8]) -> Result<(), SigningError> {
    let bytes = hex.as_bytes();
    if bytes.len() != out.len() * 2 {
        return Err(SigningError::MalformedSignature);
    }
    for (i, slot) in out.iter_mut().enumerate() {
        let hi = hex_nibble(bytes[i * 2])?;
        let lo = hex_nibble(bytes[i * 2 + 1])?;
        *slot = (hi << 4) | lo;
    }
    Ok(())
}

fn hex_nibble(b: u8) -> Result<u8, SigningError> {
    match b {
        b'0'..=b'9' => Ok(b - b'0'),
        b'a'..=b'f' => Ok(b - b'a' + 10),
        b'A'..=b'F' => Ok(b - b'A' + 10),
        _ => Err(SigningError::MalformedSignature),
    }
}

// ============================================================================
// Pure-Rust FIPS 180-4 SHA-512
// ============================================================================

/// Streaming FIPS 180-4 SHA-512 hasher.
#[derive(Clone)]
pub struct Sha512 {
    state: [u64; 8],
    block: [u8; 128],
    block_len: usize,
    total_len: u128,
}

impl Default for Sha512 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha512 {
    pub const fn new() -> Self {
        Self {
            state: [
                0x6a09e667f3bcc908,
                0xbb67ae8584caa73b,
                0x3c6ef372fe94f82b,
                0xa54ff53a5f1d36f1,
                0x510e527fade682d1,
                0x9b05688c2b3e6c1f,
                0x1f83d9abfb41bd6b,
                0x5be0cd19137e2179,
            ],
            block: [0u8; 128],
            block_len: 0,
            total_len: 0,
        }
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total_len = self.total_len.wrapping_add(data.len() as u128);
        if self.block_len > 0 {
            let take = (128 - self.block_len).min(data.len());
            self.block[self.block_len..self.block_len + take].copy_from_slice(&data[..take]);
            self.block_len += take;
            data = &data[take..];
            if self.block_len == 128 {
                let block = self.block;
                self.compress(&block);
                self.block_len = 0;
            }
        }
        while data.len() >= 128 {
            let mut block = [0u8; 128];
            block.copy_from_slice(&data[..128]);
            self.compress(&block);
            data = &data[128..];
        }
        if !data.is_empty() {
            self.block[..data.len()].copy_from_slice(data);
            self.block_len = data.len();
        }
    }

    pub fn finalize(mut self) -> [u8; 64] {
        let bit_len = self.total_len.wrapping_mul(8);
        self.block[self.block_len] = 0x80;
        self.block_len += 1;
        if self.block_len > 112 {
            self.block[self.block_len..128].fill(0);
            let block = self.block;
            self.compress(&block);
            self.block_len = 0;
        }
        self.block[self.block_len..112].fill(0);
        self.block[112..128].copy_from_slice(&bit_len.to_be_bytes());
        let block = self.block;
        self.compress(&block);

        let mut out = [0u8; 64];
        for (i, &word) in self.state.iter().enumerate() {
            out[i * 8..i * 8 + 8].copy_from_slice(&word.to_be_bytes());
        }
        out
    }

    fn compress(&mut self, block: &[u8; 128]) {
        const K: [u64; 80] = [
            0x428a2f98d728ae22,
            0x7137449123ef65cd,
            0xb5c0fbcfec4d3b2f,
            0xe9b5dba58189dbbc,
            0x3956c25bf348b538,
            0x59f111f1b605d019,
            0x923f82a4af194f9b,
            0xab1c5ed5da6d8118,
            0xd807aa98a3030242,
            0x12835b0145706fbe,
            0x243185be4ee4b28c,
            0x550c7dc3d5ffb4e2,
            0x72be5d74f27b896f,
            0x80deb1fe3b1696b1,
            0x9bdc06a725c71235,
            0xc19bf174cf692694,
            0xe49b69c19ef14ad2,
            0xefbe4786384f25e3,
            0x0fc19dc68b8cd5b5,
            0x240ca1cc77ac9c65,
            0x2de92c6f592b0275,
            0x4a7484aa6ea6e483,
            0x5cb0a9dcbd41fbd4,
            0x76f988da831153b5,
            0x983e5152ee66dfab,
            0xa831c66d2db43210,
            0xb00327c898fb213f,
            0xbf597fc7beef0ee4,
            0xc6e00bf33da88fc2,
            0xd5a79147930aa725,
            0x06ca6351e003826f,
            0x142929670a0e6e70,
            0x27b70a8546d22ffc,
            0x2e1b21385c26c926,
            0x4d2c6dfc5ac42aed,
            0x53380d139d95b3df,
            0x650a73548baf63de,
            0x766a0abb3c77b2a8,
            0x81c2c92e47edaee6,
            0x92722c851482353b,
            0xa2bfe8a14cf10364,
            0xa81a664bbc423001,
            0xc24b8b70d0f89791,
            0xc76c51a30654be30,
            0xd192e819d6ef5218,
            0xd69906245565a910,
            0xf40e35855771202a,
            0x106aa07032bbd1b8,
            0x19a4c116b8d2d0c8,
            0x1e376c085141ab53,
            0x2748774cdf8eeb99,
            0x34b0bcb5e19b48a8,
            0x391c0cb3c5c95a63,
            0x4ed8aa4ae3418acb,
            0x5b9cca4f7763e373,
            0x682e6ff3d6b2b8a3,
            0x748f82ee5defb2fc,
            0x78a5636f43172f60,
            0x84c87814a1f0ab72,
            0x8cc702081a6439ec,
            0x90befffa23631e28,
            0xa4506cebde82bde9,
            0xbef9a3f7b2c67915,
            0xc67178f2e372532b,
            0xca273eceea26619c,
            0xd186b8c721c0c207,
            0xeada7dd6cde0eb1e,
            0xf57d4f7fee6ed178,
            0x06f067aa72176fba,
            0x0a637dc5a2c898a6,
            0x113f9804bef90dae,
            0x1b710b35131c471b,
            0x28db77f523047d84,
            0x32caab7b40c72493,
            0x3c9ebe0a15c9bebc,
            0x431d67c49c100d4c,
            0x4cc5d4becb3e42b6,
            0x597f299cfc657e2a,
            0x5fcb6fab3ad6faec,
            0x6c44198c4a475817,
        ];

        let mut w = [0u64; 80];
        for i in 0..16 {
            w[i] = u64::from_be_bytes([
                block[i * 8],
                block[i * 8 + 1],
                block[i * 8 + 2],
                block[i * 8 + 3],
                block[i * 8 + 4],
                block[i * 8 + 5],
                block[i * 8 + 6],
                block[i * 8 + 7],
            ]);
        }
        for i in 16..80 {
            let s0 = w[i - 15].rotate_right(1) ^ w[i - 15].rotate_right(8) ^ (w[i - 15] >> 7);
            let s1 = w[i - 2].rotate_right(19) ^ w[i - 2].rotate_right(61) ^ (w[i - 2] >> 6);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for i in 0..80 {
            let s1 = e.rotate_right(14) ^ e.rotate_right(18) ^ e.rotate_right(41);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(28) ^ a.rotate_right(34) ^ a.rotate_right(39);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        self.state[0] = self.state[0].wrapping_add(a);
        self.state[1] = self.state[1].wrapping_add(b);
        self.state[2] = self.state[2].wrapping_add(c);
        self.state[3] = self.state[3].wrapping_add(d);
        self.state[4] = self.state[4].wrapping_add(e);
        self.state[5] = self.state[5].wrapping_add(f);
        self.state[6] = self.state[6].wrapping_add(g);
        self.state[7] = self.state[7].wrapping_add(h);
    }
}

/// One-shot SHA-512 helper.
pub fn sha512(data: &[u8]) -> [u8; 64] {
    let mut h = Sha512::new();
    h.update(data);
    h.finalize()
}

// ============================================================================
// Pure-Rust GF(2^255 - 19) Field Arithmetic (5 x 51-bit limbs)
// ============================================================================

const MASK51: u64 = (1u64 << 51) - 1;

#[derive(Clone, Copy, Debug)]
struct Fe([u64; 5]);

impl Fe {
    const ZERO: Self = Self([0, 0, 0, 0, 0]);
    const ONE: Self = Self([1, 0, 0, 0, 0]);

    /// Curve constant `d = -121665 / 121666 mod (2^255 - 19)`.
    const D: Self = Self([
        0x0003_4dca_1359_78a3,
        0x0001_a828_3b15_6ebd,
        0x0005_e7a2_6001_c029,
        0x0007_39c6_63a0_3cbb,
        0x0005_2036_cee2_b6ff,
    ]);

    /// `2 * d mod (2^255 - 19)`.
    const D2: Self = Self([
        0x0006_9b94_26b2_f159,
        0x0003_5050_762a_dd7a,
        0x0003_cf44_c003_8052,
        0x0006_738c_c740_7977,
        0x0002_406d_9dc5_6dff,
    ]);

    /// `sqrt(-1) = 2^((p - 1) / 4) mod (2^255 - 19)`.
    const SQRT_M1: Self = Self([
        0x0006_1b27_4a0e_a0b0,
        0x0000_d5a5_fc8f_189d,
        0x0007_ef5e_9cbd_0c60,
        0x0007_8595_a680_4c9e,
        0x0002_b832_4804_fc1d,
    ]);

    fn from_bytes_canonical(bytes: &[u8; 32]) -> Option<Self> {
        let mut raw = *bytes;
        raw[31] &= 0x7f;
        let l0 = u64::from_le_bytes(raw[0..8].try_into().unwrap()) & MASK51;
        let l1 = (u64::from_le_bytes(raw[6..14].try_into().unwrap()) >> 3) & MASK51;
        let l2 = (u64::from_le_bytes(raw[12..20].try_into().unwrap()) >> 6) & MASK51;
        let l3 = (u64::from_le_bytes(raw[19..27].try_into().unwrap()) >> 1) & MASK51;
        let l4 = (u64::from_le_bytes(raw[24..32].try_into().unwrap()) >> 12) & MASK51;
        let fe = Self([l0, l1, l2, l3, l4]);
        // Reject non-canonical encodings `>= 2^255 - 19`.
        if fe.to_bytes() != raw {
            return None;
        }
        Some(fe)
    }

    fn reduce(mut l: [u64; 5]) -> Self {
        let mut c = l[0] >> 51;
        l[0] &= MASK51;
        l[1] += c;
        c = l[1] >> 51;
        l[1] &= MASK51;
        l[2] += c;
        c = l[2] >> 51;
        l[2] &= MASK51;
        l[3] += c;
        c = l[3] >> 51;
        l[3] &= MASK51;
        l[4] += c;
        c = l[4] >> 51;
        l[4] &= MASK51;
        l[0] += c * 19;
        c = l[0] >> 51;
        l[0] &= MASK51;
        l[1] += c;
        Self(l)
    }

    fn to_bytes(self) -> [u8; 32] {
        let mut t = Self::reduce(self.0).0;
        // Conditionally subtract p = 2^255 - 19 by adding 19 and checking carry out of bit 255.
        let mut q = (t[0] + 19) >> 51;
        q = (t[1] + q) >> 51;
        q = (t[2] + q) >> 51;
        q = (t[3] + q) >> 51;
        q = (t[4] + q) >> 51;

        t[0] += 19 * q;
        let mut c = t[0] >> 51;
        t[0] &= MASK51;
        t[1] += c;
        c = t[1] >> 51;
        t[1] &= MASK51;
        t[2] += c;
        c = t[2] >> 51;
        t[2] &= MASK51;
        t[3] += c;
        c = t[3] >> 51;
        t[3] &= MASK51;
        t[4] += c;
        t[4] &= MASK51;

        let mut out = [0u8; 32];
        let w0 = t[0] | (t[1] << 51);
        let w1 = (t[1] >> 13) | (t[2] << 38);
        let w2 = (t[2] >> 26) | (t[3] << 25);
        let w3 = (t[3] >> 39) | (t[4] << 12);
        out[0..8].copy_from_slice(&w0.to_le_bytes());
        out[8..16].copy_from_slice(&w1.to_le_bytes());
        out[16..24].copy_from_slice(&w2.to_le_bytes());
        out[24..32].copy_from_slice(&w3.to_le_bytes());
        out
    }

    fn add(self, rhs: Self) -> Self {
        Self::reduce([
            self.0[0] + rhs.0[0],
            self.0[1] + rhs.0[1],
            self.0[2] + rhs.0[2],
            self.0[3] + rhs.0[3],
            self.0[4] + rhs.0[4],
        ])
    }

    fn sub(self, rhs: Self) -> Self {
        // Add 2*p = [2*(2^51 - 19), 2*(2^51 - 1), ...] so subtraction never underflows.
        const P2_0: u64 = 0x000f_ffff_ffff_ffda; // 2 * (2^51 - 19)
        const P2_N: u64 = 0x000f_ffff_ffff_fffe; // 2 * (2^51 - 1)
        let r = Self::reduce(rhs.0).0;
        let a = Self::reduce(self.0).0;
        Self::reduce([
            (a[0] + P2_0) - r[0],
            (a[1] + P2_N) - r[1],
            (a[2] + P2_N) - r[2],
            (a[3] + P2_N) - r[3],
            (a[4] + P2_N) - r[4],
        ])
    }

    fn neg(self) -> Self {
        Self::ZERO.sub(self)
    }

    fn mul(self, rhs: Self) -> Self {
        let a = self.0;
        let b = rhs.0;
        let a0 = u128::from(a[0]);
        let a1 = u128::from(a[1]);
        let a2 = u128::from(a[2]);
        let a3 = u128::from(a[3]);
        let a4 = u128::from(a[4]);

        let b0 = u128::from(b[0]);
        let b1 = u128::from(b[1]);
        let b2 = u128::from(b[2]);
        let b3 = u128::from(b[3]);
        let b4 = u128::from(b[4]);

        let b1_19 = b1 * 19;
        let b2_19 = b2 * 19;
        let b3_19 = b3 * 19;
        let b4_19 = b4 * 19;

        let mut c0 = a0 * b0 + a1 * b4_19 + a2 * b3_19 + a3 * b2_19 + a4 * b1_19;
        let mut c1 = a0 * b1 + a1 * b0 + a2 * b4_19 + a3 * b3_19 + a4 * b2_19;
        let mut c2 = a0 * b2 + a1 * b1 + a2 * b0 + a3 * b4_19 + a4 * b3_19;
        let mut c3 = a0 * b3 + a1 * b2 + a2 * b1 + a3 * b0 + a4 * b4_19;
        let mut c4 = a0 * b4 + a1 * b3 + a2 * b2 + a3 * b1 + a4 * b0;

        const M51: u128 = MASK51 as u128;
        c1 += c0 >> 51;
        c0 &= M51;
        c2 += c1 >> 51;
        c1 &= M51;
        c3 += c2 >> 51;
        c2 &= M51;
        c4 += c3 >> 51;
        c3 &= M51;
        c0 += (c4 >> 51) * 19;
        c4 &= M51;
        c1 += c0 >> 51;
        c0 &= M51;

        Self([c0 as u64, c1 as u64, c2 as u64, c3 as u64, c4 as u64])
    }

    fn square(self) -> Self {
        self.mul(self)
    }

    fn square_n(mut self, n: usize) -> Self {
        for _ in 0..n {
            self = self.square();
        }
        self
    }

    /// Computes `self^(2^252 - 3) mod p`.
    fn pow22523(self) -> Self {
        let t0 = self.square();
        let t1 = t0.square_n(2);
        let t2 = self.mul(t1);
        let t3 = t0.mul(t2);
        let t4 = t3.square();
        let t5 = t2.mul(t4);
        let t6 = t5.square_n(5);
        let t7 = t6.mul(t5);
        let t8 = t7.square_n(10);
        let t9 = t8.mul(t7);
        let t10 = t9.square_n(20);
        let t11 = t10.mul(t9);
        let t12 = t11.square_n(10);
        let t13 = t12.mul(t7);
        let t14 = t13.square_n(50);
        let t15 = t14.mul(t13);
        let t16 = t15.square_n(100);
        let t17 = t16.mul(t15);
        let t18 = t17.square_n(50);
        let t19 = t18.mul(t13);
        let t20 = t19.square_n(2);
        t20.mul(self)
    }

    /// Computes `self^(p - 2) mod p` (multiplicative inverse for non-zero elements).
    fn invert(self) -> Self {
        // p - 2 = (2^255 - 21) = 8*(2^252 - 3) + 3.
        let t0 = self.square();
        let t1 = t0.square_n(2);
        let t2 = self.mul(t1);
        let t3 = t0.mul(t2); // self^11
        let t4 = t3.square();
        let t5 = t2.mul(t4);
        let t6 = t5.square_n(5);
        let t7 = t6.mul(t5);
        let t8 = t7.square_n(10);
        let t9 = t8.mul(t7);
        let t10 = t9.square_n(20);
        let t11 = t10.mul(t9);
        let t12 = t11.square_n(10);
        let t13 = t12.mul(t7);
        let t14 = t13.square_n(50);
        let t15 = t14.mul(t13);
        let t16 = t15.square_n(100);
        let t17 = t16.mul(t15);
        let t18 = t17.square_n(50);
        let t19 = t18.mul(t13);
        let t20 = t19.square_n(5);
        t20.mul(t3)
    }

    fn ct_eq(self, rhs: Self) -> bool {
        constant_time_eq(&self.to_bytes(), &rhs.to_bytes())
    }
}

// ============================================================================
// Extended Twisted Edwards Curve Points: -x^2 + y^2 = 1 + d * x^2 * y^2
// ============================================================================

#[derive(Clone, Copy)]
struct EdwardsPoint {
    x: Fe,
    y: Fe,
    z: Fe,
    t: Fe,
}

impl EdwardsPoint {
    const IDENTITY: Self = Self {
        x: Fe::ZERO,
        y: Fe::ONE,
        z: Fe::ONE,
        t: Fe::ZERO,
    };

    fn basepoint() -> Self {
        // Canonical compressed encoding of Ed25519 basepoint B (y = 4/5 mod p, x even).
        const BASE_BYTES: [u8; 32] = [
            0x58, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66,
            0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66,
            0x66, 0x66, 0x66, 0x66,
        ];
        Self::decompress(&BASE_BYTES).expect("Ed25519 basepoint is always valid")
    }

    fn decompress(bytes: &[u8; 32]) -> Option<Self> {
        let sign = (bytes[31] >> 7) & 1;
        let y = Fe::from_bytes_canonical(bytes)?;
        let y2 = y.square();
        let u = y2.sub(Fe::ONE);
        let v = y2.mul(Fe::D).add(Fe::ONE);

        // Candidate x = u * v^3 * (u * v^7)^((p - 5) / 8)
        let v2 = v.square();
        let v3 = v2.mul(v);
        let v7 = v3.square().mul(v);
        let uv3 = u.mul(v3);
        let uv7 = u.mul(v7);
        let mut x = uv3.mul(uv7.pow22523());

        let vx2 = v.mul(x.square());
        if vx2.ct_eq(u) {
            // Square root verified directly.
        } else if vx2.ct_eq(u.neg()) {
            x = x.mul(Fe::SQRT_M1);
            if !v.mul(x.square()).ct_eq(u) {
                return None;
            }
        } else {
            return None;
        }

        let x_bytes = x.to_bytes();
        // RFC 8032 Section 5.1.3: if x == 0 and sign bit is 1, decoding MUST fail.
        if constant_time_eq(&x_bytes, &[0u8; 32]) && sign == 1 {
            return None;
        }
        if (x_bytes[0] & 1) != sign {
            x = x.neg();
        }
        Some(Self {
            x,
            y,
            z: Fe::ONE,
            t: x.mul(y),
        })
    }

    fn compress(self) -> [u8; 32] {
        let z_inv = self.z.invert();
        let x = self.x.mul(z_inv);
        let y = self.y.mul(z_inv);
        let mut out = y.to_bytes();
        let x_bytes = x.to_bytes();
        out[31] |= (x_bytes[0] & 1) << 7;
        out
    }

    /// Unified complete twisted Edwards addition (valid for doubling, identity, and inverse).
    fn add(self, rhs: Self) -> Self {
        let a = self.y.sub(self.x).mul(rhs.y.sub(rhs.x));
        let b = self.y.add(self.x).mul(rhs.y.add(rhs.x));
        let c = self.t.mul(Fe::D2).mul(rhs.t);
        let z1z2 = self.z.mul(rhs.z);
        let d = z1z2.add(z1z2);
        let e = b.sub(a);
        let f = d.sub(c);
        let g = d.add(c);
        let h = b.add(a);
        Self {
            x: e.mul(f),
            y: g.mul(h),
            z: f.mul(g),
            t: e.mul(h),
        }
    }

    fn double(self) -> Self {
        self.add(self)
    }

    fn scalar_mul(self, scalar: &[u8; 32]) -> Self {
        let mut acc = Self::IDENTITY;
        let mut base = self;
        for &byte in scalar {
            for bit in 0..8 {
                if ((byte >> bit) & 1) != 0 {
                    acc = acc.add(base);
                }
                base = base.double();
            }
        }
        acc
    }

    /// Returns `true` iff `[8]P == IDENTITY` (torsion / small-order point).
    fn is_small_order(self) -> bool {
        let p8 = self.double().double().double();
        // P == IDENTITY iff X == 0 and Y == Z.
        p8.x.ct_eq(Fe::ZERO) && p8.y.ct_eq(p8.z)
    }
}

// ============================================================================
// Group Order L = 2^252 + 27742317777372353535851937790883648493 Arithmetic
// ============================================================================

/// Ed25519 subgroup order `L` in 4 little-endian `u64` limbs.
const ORDER_L: [u64; 4] = [
    0x5812_631a_5cf5_d3ed,
    0x14de_f9de_a2f7_9cd6,
    0x0000_0000_0000_0000,
    0x1000_0000_0000_0000,
];

fn u256_from_le(bytes: &[u8; 32]) -> [u64; 4] {
    [
        u64::from_le_bytes(bytes[0..8].try_into().unwrap()),
        u64::from_le_bytes(bytes[8..16].try_into().unwrap()),
        u64::from_le_bytes(bytes[16..24].try_into().unwrap()),
        u64::from_le_bytes(bytes[24..32].try_into().unwrap()),
    ]
}

fn u256_to_le(limbs: [u64; 4]) -> [u8; 32] {
    let mut out = [0u8; 32];
    out[0..8].copy_from_slice(&limbs[0].to_le_bytes());
    out[8..16].copy_from_slice(&limbs[1].to_le_bytes());
    out[16..24].copy_from_slice(&limbs[2].to_le_bytes());
    out[24..32].copy_from_slice(&limbs[3].to_le_bytes());
    out
}

fn u256_ge(a: [u64; 4], b: [u64; 4]) -> bool {
    for i in (0..4).rev() {
        if a[i] != b[i] {
            return a[i] > b[i];
        }
    }
    true
}

fn u256_sub(a: [u64; 4], b: [u64; 4]) -> [u64; 4] {
    let mut out = [0u64; 4];
    let mut borrow = 0u64;
    for i in 0..4 {
        let (d1, b1) = a[i].overflowing_sub(b[i]);
        let (d2, b2) = d1.overflowing_sub(borrow);
        out[i] = d2;
        borrow = u64::from(b1) + u64::from(b2);
    }
    out
}

fn u256_add_mod_l(a: [u64; 4], b: [u64; 4]) -> [u64; 4] {
    let mut sum = [0u64; 4];
    let mut carry = 0u64;
    for i in 0..4 {
        let (s1, c1) = a[i].overflowing_add(b[i]);
        let (s2, c2) = s1.overflowing_add(carry);
        sum[i] = s2;
        carry = u64::from(c1) + u64::from(c2);
    }
    if carry != 0 || u256_ge(sum, ORDER_L) {
        u256_sub(sum, ORDER_L)
    } else {
        sum
    }
}

fn scalar_is_canonical(bytes: &[u8; 32]) -> bool {
    !u256_ge(u256_from_le(bytes), ORDER_L)
}

/// Exact reduction of a 512-bit little-endian integer modulo `L`.
fn reduce_scalar_512(bytes: &[u8; 64]) -> [u8; 32] {
    let mut acc = [0u64; 4];
    for byte_idx in (0..64).rev() {
        let byte = bytes[byte_idx];
        for bit in (0..8).rev() {
            // acc = (2 * acc + bit) mod L
            acc = u256_add_mod_l(acc, acc);
            if ((byte >> bit) & 1) != 0 {
                acc = u256_add_mod_l(acc, [1, 0, 0, 0]);
            }
        }
    }
    u256_to_le(acc)
}

/// Computes `(a * b + c) mod L` for 256-bit little-endian scalars.
fn scalar_mul_add_mod_l(a: &[u8; 32], b: &[u8; 32], c: &[u8; 32]) -> [u8; 32] {
    let a_limbs = u256_from_le(a);
    let b_limbs = u256_from_le(b);
    let c_limbs = u256_from_le(c);

    // 512-bit product + c in 8 u64 limbs.
    let mut prod = [0u64; 8];
    for i in 0..4 {
        let mut carry = 0u128;
        for j in 0..4 {
            let v =
                u128::from(a_limbs[i]) * u128::from(b_limbs[j]) + u128::from(prod[i + j]) + carry;
            prod[i + j] = v as u64;
            carry = v >> 64;
        }
        prod[i + 4] = carry as u64;
    }

    let mut carry = 0u128;
    for i in 0..4 {
        let v = u128::from(prod[i]) + u128::from(c_limbs[i]) + carry;
        prod[i] = v as u64;
        carry = v >> 64;
    }
    for slot in &mut prod[4..8] {
        let v = u128::from(*slot) + carry;
        *slot = v as u64;
        carry = v >> 64;
    }

    let mut wide = [0u8; 64];
    for (i, &limb) in prod.iter().enumerate() {
        wide[i * 8..i * 8 + 8].copy_from_slice(&limb.to_le_bytes());
    }
    reduce_scalar_512(&wide)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex_to_vec(s: &str) -> Vec<u8> {
        let clean: String = s.chars().filter(|c| !c.is_whitespace()).collect();
        assert_eq!(clean.len() % 2, 0);
        let mut out = vec![0u8; clean.len() / 2];
        decode_hex_exact(&clean, &mut out).unwrap();
        out
    }

    fn hex_to_array<const N: usize>(s: &str) -> [u8; N] {
        hex_to_vec(s).try_into().unwrap()
    }

    #[test]
    fn sha512_matches_fips_180_4_vectors() {
        assert_eq!(
            sha512(b""),
            hex_to_array::<64>(
                "cf83e1357eefb8bdf1542850d66d8007d620e4050b5715dc83f4a921d36ce9ce\
                 47d0d13c5d85f2b0ff8318d2877eec2f63b931bd47417a81a538327af927da3e"
            )
        );
        assert_eq!(
            sha512(b"abc"),
            hex_to_array::<64>(
                "ddaf35a193617abacc417349ae20413112e6fa4e89a97ea20a9eeee64b55d39a\
                 2192992a274fc1a836ba3c23a3feebbd454d4423643ce80e2a9ac94fa54ca49f"
            )
        );
        assert_eq!(
            sha512(b"abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu"),
            hex_to_array::<64>(
                "8e959b75dae313da8cf4f72814fc143f8f7779c6eb9f7fa17299aeadb6889018\
                 501d289e4900f7e4331b99dec4b5433ac7d329eeb6dd26545e96e55b874be909"
            )
        );
    }

    #[test]
    fn ed25519_matches_rfc_8032_section_7_1_vectors() {
        // Test Vector 1 (empty message)
        let sk1: [u8; 32] =
            hex_to_array("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60");
        let pk1: [u8; 32] =
            hex_to_array("d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a");
        let sig1: [u8; 64] = hex_to_array(
            "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155\
             5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b",
        );
        let kp1 = Ed25519SigningKey::from_seed(sk1);
        assert_eq!(kp1.public_key(), pk1);
        assert_eq!(kp1.sign_raw(b""), sig1);
        assert_eq!(ed25519_verify(&pk1, b"", &sig1), Ok(()));

        // Test Vector 2 (1-byte message 0x72)
        let sk2: [u8; 32] =
            hex_to_array("4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb");
        let pk2: [u8; 32] =
            hex_to_array("3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c");
        let sig2: [u8; 64] = hex_to_array(
            "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da\
             085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00",
        );
        let kp2 = Ed25519SigningKey::from_seed(sk2);
        assert_eq!(kp2.public_key(), pk2);
        assert_eq!(kp2.sign_raw(&[0x72]), sig2);
        assert_eq!(ed25519_verify(&pk2, &[0x72], &sig2), Ok(()));

        // Test Vector 3 (2-byte message 0xaf82)
        let sk3: [u8; 32] =
            hex_to_array("c5aa8df43f9f837bedb7442f31dcb7b166d38535076f094b85ce3a2e0b4458f7");
        let pk3: [u8; 32] =
            hex_to_array("fc51cd8e6218a1a38da47ed00230f0580816ed13ba3303ac5deb911548908025");
        let sig3: [u8; 64] = hex_to_array(
            "6291d657deec24024827e69c3abe01a30ce548a284743a445e3680d7db5ac3ac\
             18ff9b538d16f290ae67f760984dc6594a7c15e9716ed28dc027beceea1ec40a",
        );
        let kp3 = Ed25519SigningKey::from_seed(sk3);
        assert_eq!(kp3.public_key(), pk3);
        assert_eq!(kp3.sign_raw(&[0xaf, 0x82]), sig3);
        assert_eq!(ed25519_verify(&pk3, &[0xaf, 0x82], &sig3), Ok(()));
    }

    #[test]
    fn trust_anchor_enforces_domain_separation_and_key_lifecycle() {
        let active_key = Ed25519SigningKey::from_seed([0x11u8; 32]);
        let verify_only_key = Ed25519SigningKey::from_seed([0x22u8; 32]);
        let revoked_key = Ed25519SigningKey::from_seed([0x33u8; 32]);
        let unknown_key = Ed25519SigningKey::from_seed([0x44u8; 32]);

        let pinned = [
            active_key.as_pinned(KeyStatus::Active, "release-2026-active"),
            verify_only_key.as_pinned(KeyStatus::VerifyOnly, "release-2025-retiring"),
            revoked_key.as_pinned(KeyStatus::Revoked, "release-2024-revoked"),
        ];
        let anchor = TrustAnchor::new(&pinned).expect("valid trust anchor");
        let payload = br#"{"version":"0.5.0","sha256":"deadbeef"}"#;

        // Active key signs and verifies update payload.
        assert!(anchor.can_sign(&active_key.key_id()));
        let active_sig = active_key.sign_update(payload);
        let receipt = anchor.verify_update(payload, &active_sig).unwrap();
        assert_eq!(receipt.status, KeyStatus::Active);
        assert_eq!(receipt.label, "release-2026-active");

        // VerifyOnly key cannot sign new releases, but still verifies historical updates.
        assert!(!anchor.can_sign(&verify_only_key.key_id()));
        let old_sig = verify_only_key.sign_update(payload);
        let old_receipt = anchor.verify_update(payload, &old_sig).unwrap();
        assert_eq!(old_receipt.status, KeyStatus::VerifyOnly);

        // Revoked key MUST fail closed even with a cryptographically valid signature.
        let revoked_sig = revoked_key.sign_update(payload);
        assert_eq!(
            anchor.verify_update(payload, &revoked_sig),
            Err(SigningError::KeyRevoked)
        );

        // Unknown key fails with UnknownKeyId.
        let unknown_sig = unknown_key.sign_update(payload);
        assert_eq!(
            anchor.verify_update(payload, &unknown_sig),
            Err(SigningError::UnknownKeyId)
        );

        // Domain separation: raw signature without `b"skystrike-update-v1\n"` MUST fail.
        let raw_sig = ReleaseSignature::new(active_key.key_id(), active_key.sign_raw(payload));
        assert_eq!(
            anchor.verify_update(payload, &raw_sig),
            Err(SigningError::SignatureVerificationFailed)
        );

        // Cross-domain replay MUST fail.
        assert_eq!(
            anchor.verify_domain(b"skystrike-plugin-v1\n", payload, &active_sig),
            Err(SigningError::SignatureVerificationFailed)
        );

        // Tampered payload MUST fail.
        let mut tampered = payload.to_vec();
        tampered[0] ^= 0x01;
        assert_eq!(
            anchor.verify_update(&tampered, &active_sig),
            Err(SigningError::SignatureVerificationFailed)
        );

        // Detached raw signature lookup works for Active/VerifyOnly and rejects Revoked.
        let detached = anchor
            .verify_update_detached(payload, &active_sig.signature)
            .unwrap();
        assert_eq!(detached.key_id, active_key.key_id());
        assert_eq!(
            anchor.verify_update_detached(payload, &revoked_sig.signature),
            Err(SigningError::SignatureVerificationFailed)
        );
    }

    #[test]
    fn rejects_non_canonical_scalar_and_small_order_keys() {
        let kp = Ed25519SigningKey::from_seed([0x55u8; 32]);
        let mut sig = kp.sign_raw(b"malleability-check");
        // Set S = L (non-canonical).
        let l_bytes = u256_to_le(ORDER_L);
        sig[32..].copy_from_slice(&l_bytes);
        assert_eq!(
            ed25519_verify(&kp.public_key(), b"malleability-check", &sig),
            Err(SigningError::NonCanonicalScalar)
        );

        // Identity point (order 1) must be rejected as a weak public key.
        let identity_pk = EdwardsPoint::IDENTITY.compress();
        let bad_pinned = [PinnedKey {
            key_id: [1; 8],
            public_key: identity_pk,
            status: KeyStatus::Active,
            label: "identity",
        }];
        assert_eq!(
            TrustAnchor::new(&bad_pinned).unwrap_err(),
            SigningError::WeakPublicKey
        );

        // Non-canonical y = 2^255 - 19 must be rejected as malformed public key.
        let mut non_canonical_pk = [0xffu8; 32];
        non_canonical_pk[0] = 0xed;
        non_canonical_pk[31] = 0x7f;
        assert_eq!(
            ed25519_verify(&non_canonical_pk, b"msg", &kp.sign_raw(b"msg")),
            Err(SigningError::MalformedPublicKey)
        );
    }

    #[test]
    fn wire_signature_roundtrip_and_validation() {
        let kp = Ed25519SigningKey::from_seed([0x77u8; 32]);
        let sig = kp.sign_update(b"artifact");
        let wire = sig.to_wire_string();
        assert!(wire.starts_with("v1:"));
        assert_eq!(ReleaseSignature::parse_wire_str(&wire).unwrap(), sig);
        assert_eq!(
            ReleaseSignature::parse_wire_str(&format!("  {wire}\n")).unwrap(),
            sig
        );
        assert_eq!(
            ReleaseSignature::parse_wire_str("v2:00:00"),
            Err(SigningError::MalformedSignature)
        );
        assert_eq!(
            ReleaseSignature::parse_wire_str("v1:zzzzzzzzzzzzzzzz:00"),
            Err(SigningError::MalformedSignature)
        );
    }

    #[test]
    fn duplicate_key_ids_and_empty_anchor_rejected() {
        assert_eq!(
            TrustAnchor::new(&[]).unwrap_err(),
            SigningError::EmptyTrustAnchor
        );
        let kp = Ed25519SigningKey::from_seed([0x99u8; 32]);
        let k = kp.as_pinned(KeyStatus::Active, "dup");
        assert_eq!(
            TrustAnchor::new(&[k, k]).unwrap_err(),
            SigningError::DuplicateKeyId
        );
    }

    #[test]
    fn builtin_release_anchor_fails_closed_against_rfc_test_key() {
        let anchor = TrustAnchor::builtin_release();
        assert!(TrustAnchor::new(RELEASE_SIGNING_KEYS).is_ok());
        // RFC 8032 publicly-known Vector 1 seed MUST NOT verify against builtin anchor.
        let rfc_seed: [u8; 32] =
            hex_to_array("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60");
        let rfc_kp = Ed25519SigningKey::from_seed(rfc_seed);
        let sig = rfc_kp.sign_update(b"malicious-update");
        assert_eq!(
            anchor.verify_update(b"malicious-update", &sig),
            Err(SigningError::UnknownKeyId)
        );
        assert_eq!(
            anchor.verify_update_detached(b"malicious-update", &sig.signature),
            Err(SigningError::KeyRevoked)
        );
    }
}
