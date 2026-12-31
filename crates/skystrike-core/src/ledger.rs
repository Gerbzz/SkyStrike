//! Control-plane ledgers and crash-safe persistence:
//!
//! - [`json_codec`]: Zero-dependency pure-Rust RFC 8259 / RFC 8785 (JCS) canonical JSON
//!   codec (`serde::Serializer` + `serde::Deserializer`) and FIPS 180-4 SHA-256 hashing.
//! - [`IdempotencyLedger`]: Bounded `Reserved | Running | Completed` store returning
//!   `New | Join | Replay | Conflict | OwnerLost` with Condvar fan-out and canonical
//!   request hashing.
//! - [`RequestLedger`]: `128`-record / `1 MiB` byte-budgeted request receipt ledger with
//!   image-first eviction and monotonic privacy watermark.
//! - [`ActionLedger`]: Crash-safe CAS action authorization & dispatch ledger
//!   (`Pending -> Authorized -> Dispatching -> Completed | Unknown | Denied`) backed by
//!   checksummed JSON WAL + atomic snapshot persistence and startup `recover_in_flight()`.
//! - [`TaskStore`]: Crash-safe CAS task lifecycle & monotonic event store backed by
//!   checksummed JSON WAL + atomic snapshot persistence and `recover_in_flight()`.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fs::{self, File, OpenOptions};
use std::hash::Hash;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use crate::authority::{ExecutionEpoch, StrikeError, serde_decimal};

// ============================================================================
// Pure-Rust RFC 8259 / RFC 8785 Canonical JSON Codec & FIPS 180-4 SHA-256
// ============================================================================

/// Zero-dependency pure-Rust RFC 8259 / RFC 8785 (JCS) JSON codec and SHA-256 digest helpers.
pub mod json_codec {
    use super::*;
    use std::cmp::Ordering as CmpOrdering;
    use std::fmt;

    use serde::de::{
        self, Deserializer, EnumAccess, IntoDeserializer, MapAccess, SeqAccess, VariantAccess,
        Visitor,
    };
    use serde::ser::{
        self, SerializeMap, SerializeSeq, SerializeStruct, SerializeStructVariant, SerializeTuple,
        SerializeTupleStruct, SerializeTupleVariant, Serializer,
    };

    const MAX_JSON_DEPTH: usize = 64;

    static TMP_COUNTER: AtomicU64 = AtomicU64::new(1);

    /// Dynamically typed JSON value supporting strict RFC 8259 parsing and RFC 8785 canonical emission.
    #[derive(Debug, Clone, PartialEq)]
    pub enum JsonValue {
        Null,
        Bool(bool),
        Int(i64),
        UInt(u64),
        Float(f64),
        String(String),
        Array(Vec<JsonValue>),
        Object(BTreeMap<String, JsonValue>),
    }

    impl JsonValue {
        /// Constructs a `JsonValue::Object` from key/value pairs.
        pub fn object<I, K>(iter: I) -> Self
        where
            I: IntoIterator<Item = (K, JsonValue)>,
            K: Into<String>,
        {
            Self::Object(iter.into_iter().map(|(k, v)| (k.into(), v)).collect())
        }

        /// Returns the inner string slice if this value is `JsonValue::String`.
        pub fn as_str(&self) -> Option<&str> {
            match self {
                Self::String(s) => Some(s),
                _ => None,
            }
        }

        /// Returns a field from a JSON object by key.
        pub fn get(&self, key: &str) -> Option<&JsonValue> {
            match self {
                Self::Object(map) => map.get(key),
                _ => None,
            }
        }
    }

    impl Serialize for JsonValue {
        fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            match self {
                Self::Null => serializer.serialize_unit(),
                Self::Bool(b) => serializer.serialize_bool(*b),
                Self::Int(i) => serializer.serialize_i64(*i),
                Self::UInt(u) => serializer.serialize_u64(*u),
                Self::Float(f) => {
                    if !f.is_finite() {
                        return Err(ser::Error::custom(
                            "non-finite float cannot be serialized to JSON",
                        ));
                    }
                    serializer.serialize_f64(*f)
                }
                Self::String(s) => serializer.serialize_str(s),
                Self::Array(items) => {
                    let mut seq = serializer.serialize_seq(Some(items.len()))?;
                    for item in items {
                        seq.serialize_element(item)?;
                    }
                    seq.end()
                }
                Self::Object(map) => {
                    let mut m = serializer.serialize_map(Some(map.len()))?;
                    for (k, v) in map {
                        m.serialize_entry(k, v)?;
                    }
                    m.end()
                }
            }
        }
    }

    impl<'de> Deserialize<'de> for JsonValue {
        fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
            struct JsonValueVisitor;
            impl<'de> Visitor<'de> for JsonValueVisitor {
                type Value = JsonValue;

                fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                    f.write_str("any valid JSON value")
                }

                fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
                    Ok(JsonValue::Null)
                }

                fn visit_none<E: de::Error>(self) -> Result<Self::Value, E> {
                    Ok(JsonValue::Null)
                }

                fn visit_some<D: Deserializer<'de>>(
                    self,
                    deserializer: D,
                ) -> Result<Self::Value, D::Error> {
                    Deserialize::deserialize(deserializer)
                }

                fn visit_bool<E: de::Error>(self, v: bool) -> Result<Self::Value, E> {
                    Ok(JsonValue::Bool(v))
                }

                fn visit_i64<E: de::Error>(self, v: i64) -> Result<Self::Value, E> {
                    if v >= 0 {
                        Ok(JsonValue::UInt(v as u64))
                    } else {
                        Ok(JsonValue::Int(v))
                    }
                }

                fn visit_u64<E: de::Error>(self, v: u64) -> Result<Self::Value, E> {
                    Ok(JsonValue::UInt(v))
                }

                fn visit_f64<E: de::Error>(self, v: f64) -> Result<Self::Value, E> {
                    if !v.is_finite() {
                        return Err(E::custom("non-finite float is invalid in JSON"));
                    }
                    Ok(JsonValue::Float(v))
                }

                fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
                    Ok(JsonValue::String(v.to_owned()))
                }

                fn visit_string<E: de::Error>(self, v: String) -> Result<Self::Value, E> {
                    Ok(JsonValue::String(v))
                }

                fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                    let mut out = Vec::new();
                    while let Some(elem) = seq.next_element()? {
                        out.push(elem);
                    }
                    Ok(JsonValue::Array(out))
                }

                fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                    let mut out = BTreeMap::new();
                    while let Some((k, v)) = map.next_entry::<String, JsonValue>()? {
                        out.insert(k, v);
                    }
                    Ok(JsonValue::Object(out))
                }
            }
            deserializer.deserialize_any(JsonValueVisitor)
        }
    }

    #[derive(Debug, Clone)]
    struct CodecError(String);

    impl fmt::Display for CodecError {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str(&self.0)
        }
    }

    impl std::error::Error for CodecError {}

    impl ser::Error for CodecError {
        fn custom<T: fmt::Display>(msg: T) -> Self {
            Self(msg.to_string())
        }
    }

    impl de::Error for CodecError {
        fn custom<T: fmt::Display>(msg: T) -> Self {
            Self(msg.to_string())
        }
    }

    // ---- Serializer into JsonValue ----

    struct ValueSerializer;

    impl Serializer for ValueSerializer {
        type Ok = JsonValue;
        type Error = CodecError;
        type SerializeSeq = SeqSer;
        type SerializeTuple = SeqSer;
        type SerializeTupleStruct = SeqSer;
        type SerializeTupleVariant = TupleVariantSer;
        type SerializeMap = MapSer;
        type SerializeStruct = MapSer;
        type SerializeStructVariant = StructVariantSer;

        fn is_human_readable(&self) -> bool {
            true
        }

        fn serialize_bool(self, v: bool) -> Result<JsonValue, CodecError> {
            Ok(JsonValue::Bool(v))
        }
        fn serialize_i8(self, v: i8) -> Result<JsonValue, CodecError> {
            self.serialize_i64(i64::from(v))
        }
        fn serialize_i16(self, v: i16) -> Result<JsonValue, CodecError> {
            self.serialize_i64(i64::from(v))
        }
        fn serialize_i32(self, v: i32) -> Result<JsonValue, CodecError> {
            self.serialize_i64(i64::from(v))
        }
        fn serialize_i64(self, v: i64) -> Result<JsonValue, CodecError> {
            if v >= 0 {
                Ok(JsonValue::UInt(v as u64))
            } else {
                Ok(JsonValue::Int(v))
            }
        }
        fn serialize_u8(self, v: u8) -> Result<JsonValue, CodecError> {
            Ok(JsonValue::UInt(u64::from(v)))
        }
        fn serialize_u16(self, v: u16) -> Result<JsonValue, CodecError> {
            Ok(JsonValue::UInt(u64::from(v)))
        }
        fn serialize_u32(self, v: u32) -> Result<JsonValue, CodecError> {
            Ok(JsonValue::UInt(u64::from(v)))
        }
        fn serialize_u64(self, v: u64) -> Result<JsonValue, CodecError> {
            Ok(JsonValue::UInt(v))
        }
        fn serialize_f32(self, v: f32) -> Result<JsonValue, CodecError> {
            self.serialize_f64(f64::from(v))
        }
        fn serialize_f64(self, v: f64) -> Result<JsonValue, CodecError> {
            if !v.is_finite() {
                return Err(CodecError("non-finite float in JSON serialization".into()));
            }
            Ok(JsonValue::Float(v))
        }
        fn serialize_char(self, v: char) -> Result<JsonValue, CodecError> {
            Ok(JsonValue::String(v.to_string()))
        }
        fn serialize_str(self, v: &str) -> Result<JsonValue, CodecError> {
            Ok(JsonValue::String(v.to_owned()))
        }
        fn serialize_bytes(self, v: &[u8]) -> Result<JsonValue, CodecError> {
            Ok(JsonValue::Array(
                v.iter().map(|&b| JsonValue::UInt(u64::from(b))).collect(),
            ))
        }
        fn serialize_none(self) -> Result<JsonValue, CodecError> {
            Ok(JsonValue::Null)
        }
        fn serialize_some<T: ?Sized + Serialize>(self, value: &T) -> Result<JsonValue, CodecError> {
            value.serialize(self)
        }
        fn serialize_unit(self) -> Result<JsonValue, CodecError> {
            Ok(JsonValue::Null)
        }
        fn serialize_unit_struct(self, _name: &'static str) -> Result<JsonValue, CodecError> {
            Ok(JsonValue::Null)
        }
        fn serialize_unit_variant(
            self,
            _name: &'static str,
            _idx: u32,
            variant: &'static str,
        ) -> Result<JsonValue, CodecError> {
            Ok(JsonValue::String(variant.to_owned()))
        }
        fn serialize_newtype_struct<T: ?Sized + Serialize>(
            self,
            _name: &'static str,
            value: &T,
        ) -> Result<JsonValue, CodecError> {
            value.serialize(self)
        }
        fn serialize_newtype_variant<T: ?Sized + Serialize>(
            self,
            _name: &'static str,
            _idx: u32,
            variant: &'static str,
            value: &T,
        ) -> Result<JsonValue, CodecError> {
            let mut map = BTreeMap::new();
            map.insert(variant.to_owned(), value.serialize(ValueSerializer)?);
            Ok(JsonValue::Object(map))
        }
        fn serialize_seq(self, len: Option<usize>) -> Result<SeqSer, CodecError> {
            Ok(SeqSer(Vec::with_capacity(len.unwrap_or(0))))
        }
        fn serialize_tuple(self, len: usize) -> Result<SeqSer, CodecError> {
            Ok(SeqSer(Vec::with_capacity(len)))
        }
        fn serialize_tuple_struct(
            self,
            _name: &'static str,
            len: usize,
        ) -> Result<SeqSer, CodecError> {
            Ok(SeqSer(Vec::with_capacity(len)))
        }
        fn serialize_tuple_variant(
            self,
            _name: &'static str,
            _idx: u32,
            variant: &'static str,
            len: usize,
        ) -> Result<TupleVariantSer, CodecError> {
            Ok(TupleVariantSer {
                variant: variant.to_owned(),
                items: Vec::with_capacity(len),
            })
        }
        fn serialize_map(self, _len: Option<usize>) -> Result<MapSer, CodecError> {
            Ok(MapSer {
                map: BTreeMap::new(),
                next_key: None,
            })
        }
        fn serialize_struct(self, _name: &'static str, _len: usize) -> Result<MapSer, CodecError> {
            Ok(MapSer {
                map: BTreeMap::new(),
                next_key: None,
            })
        }
        fn serialize_struct_variant(
            self,
            _name: &'static str,
            _idx: u32,
            variant: &'static str,
            _len: usize,
        ) -> Result<StructVariantSer, CodecError> {
            Ok(StructVariantSer {
                variant: variant.to_owned(),
                map: BTreeMap::new(),
            })
        }
    }

    struct SeqSer(Vec<JsonValue>);
    impl SerializeSeq for SeqSer {
        type Ok = JsonValue;
        type Error = CodecError;
        fn serialize_element<T: ?Sized + Serialize>(
            &mut self,
            value: &T,
        ) -> Result<(), CodecError> {
            self.0.push(value.serialize(ValueSerializer)?);
            Ok(())
        }
        fn end(self) -> Result<JsonValue, CodecError> {
            Ok(JsonValue::Array(self.0))
        }
    }
    impl SerializeTuple for SeqSer {
        type Ok = JsonValue;
        type Error = CodecError;
        fn serialize_element<T: ?Sized + Serialize>(
            &mut self,
            value: &T,
        ) -> Result<(), CodecError> {
            self.0.push(value.serialize(ValueSerializer)?);
            Ok(())
        }
        fn end(self) -> Result<JsonValue, CodecError> {
            Ok(JsonValue::Array(self.0))
        }
    }
    impl SerializeTupleStruct for SeqSer {
        type Ok = JsonValue;
        type Error = CodecError;
        fn serialize_field<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), CodecError> {
            self.0.push(value.serialize(ValueSerializer)?);
            Ok(())
        }
        fn end(self) -> Result<JsonValue, CodecError> {
            Ok(JsonValue::Array(self.0))
        }
    }

    struct TupleVariantSer {
        variant: String,
        items: Vec<JsonValue>,
    }
    impl SerializeTupleVariant for TupleVariantSer {
        type Ok = JsonValue;
        type Error = CodecError;
        fn serialize_field<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), CodecError> {
            self.items.push(value.serialize(ValueSerializer)?);
            Ok(())
        }
        fn end(self) -> Result<JsonValue, CodecError> {
            let mut map = BTreeMap::new();
            map.insert(self.variant, JsonValue::Array(self.items));
            Ok(JsonValue::Object(map))
        }
    }

    struct MapSer {
        map: BTreeMap<String, JsonValue>,
        next_key: Option<String>,
    }
    impl SerializeMap for MapSer {
        type Ok = JsonValue;
        type Error = CodecError;
        fn serialize_key<T: ?Sized + Serialize>(&mut self, key: &T) -> Result<(), CodecError> {
            let k = match key.serialize(ValueSerializer)? {
                JsonValue::String(s) => s,
                JsonValue::Int(i) => i.to_string(),
                JsonValue::UInt(u) => u.to_string(),
                JsonValue::Bool(b) => b.to_string(),
                _ => {
                    return Err(CodecError(
                        "JSON object key must be a string or scalar".into(),
                    ));
                }
            };
            self.next_key = Some(k);
            Ok(())
        }
        fn serialize_value<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), CodecError> {
            let k = self
                .next_key
                .take()
                .ok_or_else(|| CodecError("serialize_value called before serialize_key".into()))?;
            self.map.insert(k, value.serialize(ValueSerializer)?);
            Ok(())
        }
        fn end(self) -> Result<JsonValue, CodecError> {
            Ok(JsonValue::Object(self.map))
        }
    }
    impl SerializeStruct for MapSer {
        type Ok = JsonValue;
        type Error = CodecError;
        fn serialize_field<T: ?Sized + Serialize>(
            &mut self,
            key: &'static str,
            value: &T,
        ) -> Result<(), CodecError> {
            self.map
                .insert(key.to_owned(), value.serialize(ValueSerializer)?);
            Ok(())
        }
        fn end(self) -> Result<JsonValue, CodecError> {
            Ok(JsonValue::Object(self.map))
        }
    }

    struct StructVariantSer {
        variant: String,
        map: BTreeMap<String, JsonValue>,
    }
    impl SerializeStructVariant for StructVariantSer {
        type Ok = JsonValue;
        type Error = CodecError;
        fn serialize_field<T: ?Sized + Serialize>(
            &mut self,
            key: &'static str,
            value: &T,
        ) -> Result<(), CodecError> {
            self.map
                .insert(key.to_owned(), value.serialize(ValueSerializer)?);
            Ok(())
        }
        fn end(self) -> Result<JsonValue, CodecError> {
            let mut outer = BTreeMap::new();
            outer.insert(self.variant, JsonValue::Object(self.map));
            Ok(JsonValue::Object(outer))
        }
    }

    // ---- Deserializer from JsonValue ----

    struct ValueDeserializer(JsonValue);

    impl<'de> Deserializer<'de> for ValueDeserializer {
        type Error = CodecError;

        fn is_human_readable(&self) -> bool {
            true
        }

        fn deserialize_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, CodecError> {
            match self.0 {
                JsonValue::Null => visitor.visit_unit(),
                JsonValue::Bool(b) => visitor.visit_bool(b),
                JsonValue::Int(i) => visitor.visit_i64(i),
                JsonValue::UInt(u) => visitor.visit_u64(u),
                JsonValue::Float(f) => visitor.visit_f64(f),
                JsonValue::String(s) => visitor.visit_string(s),
                JsonValue::Array(items) => visitor.visit_seq(SeqDe(items.into_iter())),
                JsonValue::Object(map) => visitor.visit_map(MapDe {
                    iter: map.into_iter(),
                    value: None,
                }),
            }
        }

        fn deserialize_option<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, CodecError> {
            match self.0 {
                JsonValue::Null => visitor.visit_none(),
                other => visitor.visit_some(ValueDeserializer(other)),
            }
        }

        fn deserialize_newtype_struct<V: Visitor<'de>>(
            self,
            _name: &'static str,
            visitor: V,
        ) -> Result<V::Value, CodecError> {
            visitor.visit_newtype_struct(self)
        }

        fn deserialize_enum<V: Visitor<'de>>(
            self,
            _name: &'static str,
            _variants: &'static [&'static str],
            visitor: V,
        ) -> Result<V::Value, CodecError> {
            match self.0 {
                JsonValue::String(variant) => visitor.visit_enum(variant.into_deserializer()),
                JsonValue::Object(mut map) => {
                    if map.len() != 1 {
                        return Err(CodecError(format!(
                            "expected single-key enum object, found {} keys",
                            map.len()
                        )));
                    }
                    let (variant, payload) = map.pop_first().unwrap();
                    visitor.visit_enum(EnumDe { variant, payload })
                }
                other => Err(CodecError(format!(
                    "expected string or object for enum, found {other:?}"
                ))),
            }
        }

        fn deserialize_i8<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, CodecError> {
            visitor.visit_i8(
                to_i64(&self.0)?
                    .try_into()
                    .map_err(|_| CodecError("i8 overflow".into()))?,
            )
        }
        fn deserialize_i16<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, CodecError> {
            visitor.visit_i16(
                to_i64(&self.0)?
                    .try_into()
                    .map_err(|_| CodecError("i16 overflow".into()))?,
            )
        }
        fn deserialize_i32<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, CodecError> {
            visitor.visit_i32(
                to_i64(&self.0)?
                    .try_into()
                    .map_err(|_| CodecError("i32 overflow".into()))?,
            )
        }
        fn deserialize_i64<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, CodecError> {
            visitor.visit_i64(to_i64(&self.0)?)
        }
        fn deserialize_u8<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, CodecError> {
            visitor.visit_u8(
                to_u64(&self.0)?
                    .try_into()
                    .map_err(|_| CodecError("u8 overflow".into()))?,
            )
        }
        fn deserialize_u16<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, CodecError> {
            visitor.visit_u16(
                to_u64(&self.0)?
                    .try_into()
                    .map_err(|_| CodecError("u16 overflow".into()))?,
            )
        }
        fn deserialize_u32<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, CodecError> {
            visitor.visit_u32(
                to_u64(&self.0)?
                    .try_into()
                    .map_err(|_| CodecError("u32 overflow".into()))?,
            )
        }
        fn deserialize_u64<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, CodecError> {
            visitor.visit_u64(to_u64(&self.0)?)
        }
        fn deserialize_f32<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, CodecError> {
            visitor.visit_f32(to_f64(&self.0)? as f32)
        }
        fn deserialize_f64<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, CodecError> {
            visitor.visit_f64(to_f64(&self.0)?)
        }

        serde::forward_to_deserialize_any! {
            bool char str string bytes byte_buf unit unit_struct
            seq tuple tuple_struct map struct identifier ignored_any
        }
    }

    fn to_i64(v: &JsonValue) -> Result<i64, CodecError> {
        match v {
            JsonValue::Int(i) => Ok(*i),
            JsonValue::UInt(u) => i64::try_from(*u).map_err(|_| CodecError("i64 overflow".into())),
            _ => Err(CodecError(format!("expected integer, found {v:?}"))),
        }
    }

    fn to_u64(v: &JsonValue) -> Result<u64, CodecError> {
        match v {
            JsonValue::UInt(u) => Ok(*u),
            JsonValue::Int(i) => u64::try_from(*i)
                .map_err(|_| CodecError("negative integer for unsigned type".into())),
            _ => Err(CodecError(format!(
                "expected unsigned integer, found {v:?}"
            ))),
        }
    }

    fn to_f64(v: &JsonValue) -> Result<f64, CodecError> {
        match v {
            JsonValue::Float(f) => Ok(*f),
            JsonValue::Int(i) => Ok(*i as f64),
            JsonValue::UInt(u) => Ok(*u as f64),
            _ => Err(CodecError(format!("expected number, found {v:?}"))),
        }
    }

    struct SeqDe(std::vec::IntoIter<JsonValue>);
    impl<'de> SeqAccess<'de> for SeqDe {
        type Error = CodecError;
        fn next_element_seed<T: de::DeserializeSeed<'de>>(
            &mut self,
            seed: T,
        ) -> Result<Option<T::Value>, CodecError> {
            match self.0.next() {
                Some(v) => seed.deserialize(ValueDeserializer(v)).map(Some),
                None => Ok(None),
            }
        }
    }

    struct MapDe {
        iter: std::collections::btree_map::IntoIter<String, JsonValue>,
        value: Option<JsonValue>,
    }
    impl<'de> MapAccess<'de> for MapDe {
        type Error = CodecError;
        fn next_key_seed<K: de::DeserializeSeed<'de>>(
            &mut self,
            seed: K,
        ) -> Result<Option<K::Value>, CodecError> {
            match self.iter.next() {
                Some((k, v)) => {
                    self.value = Some(v);
                    seed.deserialize(ValueDeserializer(JsonValue::String(k)))
                        .map(Some)
                }
                None => Ok(None),
            }
        }
        fn next_value_seed<V: de::DeserializeSeed<'de>>(
            &mut self,
            seed: V,
        ) -> Result<V::Value, CodecError> {
            let v = self
                .value
                .take()
                .ok_or_else(|| CodecError("next_value_seed called before next_key_seed".into()))?;
            seed.deserialize(ValueDeserializer(v))
        }
    }

    struct EnumDe {
        variant: String,
        payload: JsonValue,
    }
    impl<'de> EnumAccess<'de> for EnumDe {
        type Error = CodecError;
        type Variant = VariantDe;
        fn variant_seed<V: de::DeserializeSeed<'de>>(
            self,
            seed: V,
        ) -> Result<(V::Value, VariantDe), CodecError> {
            let val = seed.deserialize(ValueDeserializer(JsonValue::String(self.variant)))?;
            Ok((val, VariantDe(self.payload)))
        }
    }

    struct VariantDe(JsonValue);
    impl<'de> VariantAccess<'de> for VariantDe {
        type Error = CodecError;
        fn unit_variant(self) -> Result<(), CodecError> {
            match self.0 {
                JsonValue::Null => Ok(()),
                other => Err(CodecError(format!(
                    "expected unit variant, found {other:?}"
                ))),
            }
        }
        fn newtype_variant_seed<T: de::DeserializeSeed<'de>>(
            self,
            seed: T,
        ) -> Result<T::Value, CodecError> {
            seed.deserialize(ValueDeserializer(self.0))
        }
        fn tuple_variant<V: Visitor<'de>>(
            self,
            _len: usize,
            visitor: V,
        ) -> Result<V::Value, CodecError> {
            ValueDeserializer(self.0).deserialize_seq(visitor)
        }
        fn struct_variant<V: Visitor<'de>>(
            self,
            _fields: &'static [&'static str],
            visitor: V,
        ) -> Result<V::Value, CodecError> {
            ValueDeserializer(self.0).deserialize_map(visitor)
        }
    }

    // ---- RFC 8785 Canonical JSON Formatter ----

    fn cmp_utf16(a: &str, b: &str) -> CmpOrdering {
        a.encode_utf16().cmp(b.encode_utf16())
    }

    fn write_escaped_string(s: &str, out: &mut String) {
        out.push('"');
        for ch in s.chars() {
            match ch {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                '\u{08}' => out.push_str("\\b"),
                '\u{0C}' => out.push_str("\\f"),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                c if (c as u32) < 0x20 => {
                    use std::fmt::Write as _;
                    let _ = write!(out, "\\u{:04x}", c as u32);
                }
                c => out.push(c),
            }
        }
        out.push('"');
    }

    /// Emits RFC 8785 canonical compact single-line JSON into `out`.
    pub fn write_canonical_value(value: &JsonValue, out: &mut String) -> Result<(), StrikeError> {
        use std::fmt::Write as _;
        match value {
            JsonValue::Null => out.push_str("null"),
            JsonValue::Bool(true) => out.push_str("true"),
            JsonValue::Bool(false) => out.push_str("false"),
            JsonValue::Int(i) => {
                let _ = write!(out, "{i}");
            }
            JsonValue::UInt(u) => {
                let _ = write!(out, "{u}");
            }
            JsonValue::Float(f) => {
                if !f.is_finite() {
                    return Err(StrikeError::InvalidRequest {
                        reason: "non-finite float cannot be canonically encoded".into(),
                    });
                }
                if *f == 0.0 {
                    out.push('0');
                } else {
                    let _ = write!(out, "{f}");
                }
            }
            JsonValue::String(s) => write_escaped_string(s, out),
            JsonValue::Array(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    write_canonical_value(item, out)?;
                }
                out.push(']');
            }
            JsonValue::Object(map) => {
                out.push('{');
                let mut entries: Vec<(&String, &JsonValue)> = map.iter().collect();
                entries.sort_by(|(ka, _), (kb, _)| cmp_utf16(ka, kb));
                for (i, (k, v)) in entries.into_iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    write_escaped_string(k, out);
                    out.push(':');
                    write_canonical_value(v, out)?;
                }
                out.push('}');
            }
        }
        Ok(())
    }

    // ---- Strict RFC 8259 JSON Parser ----

    struct Parser<'a> {
        bytes: &'a [u8],
        pos: usize,
        depth: usize,
    }

    impl<'a> Parser<'a> {
        fn new(input: &'a str) -> Self {
            Self {
                bytes: input.as_bytes(),
                pos: 0,
                depth: 0,
            }
        }

        fn err(&self, msg: impl Into<String>) -> StrikeError {
            StrikeError::InvalidRequest {
                reason: format!("JSON parse error at byte {}: {}", self.pos, msg.into()),
            }
        }

        fn skip_ws(&mut self) {
            while let Some(&b) = self.bytes.get(self.pos) {
                if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                    self.pos += 1;
                } else {
                    break;
                }
            }
        }

        fn peek(&self) -> Option<u8> {
            self.bytes.get(self.pos).copied()
        }

        fn parse_value(&mut self) -> Result<JsonValue, StrikeError> {
            self.skip_ws();
            let b = self.peek().ok_or_else(|| self.err("unexpected EOF"))?;
            match b {
                b'n' => self.parse_literal(b"null", JsonValue::Null),
                b't' => self.parse_literal(b"true", JsonValue::Bool(true)),
                b'f' => self.parse_literal(b"false", JsonValue::Bool(false)),
                b'"' => self.parse_string().map(JsonValue::String),
                b'[' => self.parse_array(),
                b'{' => self.parse_object(),
                b'-' | b'0'..=b'9' => self.parse_number(),
                _ => Err(self.err(format!("unexpected byte 0x{b:02x}"))),
            }
        }

        fn parse_literal(
            &mut self,
            expected: &[u8],
            value: JsonValue,
        ) -> Result<JsonValue, StrikeError> {
            if self.bytes[self.pos..].starts_with(expected) {
                self.pos += expected.len();
                Ok(value)
            } else {
                Err(self.err("invalid literal"))
            }
        }

        fn parse_hex4(&mut self) -> Result<u16, StrikeError> {
            if self.pos + 4 > self.bytes.len() {
                return Err(self.err("truncated \\uXXXX escape"));
            }
            let slice = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
                .map_err(|_| self.err("invalid UTF-8 in \\u escape"))?;
            let code = u16::from_str_radix(slice, 16)
                .map_err(|_| self.err("invalid hex in \\u escape"))?;
            self.pos += 4;
            Ok(code)
        }

        fn parse_string(&mut self) -> Result<String, StrikeError> {
            if self.peek() != Some(b'"') {
                return Err(self.err("expected '\"'"));
            }
            self.pos += 1;
            let mut out = String::new();
            let mut chunk_start = self.pos;
            while let Some(&b) = self.bytes.get(self.pos) {
                match b {
                    b'"' => {
                        let tail = std::str::from_utf8(&self.bytes[chunk_start..self.pos])
                            .map_err(|_| self.err("invalid UTF-8 in string"))?;
                        out.push_str(tail);
                        self.pos += 1;
                        return Ok(out);
                    }
                    b'\\' => {
                        let prefix = std::str::from_utf8(&self.bytes[chunk_start..self.pos])
                            .map_err(|_| self.err("invalid UTF-8 in string"))?;
                        out.push_str(prefix);
                        self.pos += 1;
                        let esc = self
                            .peek()
                            .ok_or_else(|| self.err("truncated escape sequence"))?;
                        self.pos += 1;
                        match esc {
                            b'"' => out.push('"'),
                            b'\\' => out.push('\\'),
                            b'/' => out.push('/'),
                            b'b' => out.push('\u{08}'),
                            b'f' => out.push('\u{0C}'),
                            b'n' => out.push('\n'),
                            b'r' => out.push('\r'),
                            b't' => out.push('\t'),
                            b'u' => {
                                let hi = self.parse_hex4()?;
                                if (0xD800..=0xDBFF).contains(&hi) {
                                    if !self.bytes[self.pos..].starts_with(b"\\u") {
                                        return Err(self.err("unpaired high UTF-16 surrogate"));
                                    }
                                    self.pos += 2;
                                    let lo = self.parse_hex4()?;
                                    if !(0xDC00..=0xDFFF).contains(&lo) {
                                        return Err(self.err("invalid low UTF-16 surrogate"));
                                    }
                                    let cp = 0x10000
                                        + (((u32::from(hi) - 0xD800) << 10)
                                            | (u32::from(lo) - 0xDC00));
                                    let ch = char::from_u32(cp)
                                        .ok_or_else(|| self.err("invalid surrogate scalar"))?;
                                    out.push(ch);
                                } else if (0xDC00..=0xDFFF).contains(&hi) {
                                    return Err(self.err("unpaired low UTF-16 surrogate"));
                                } else {
                                    let ch = char::from_u32(u32::from(hi))
                                        .ok_or_else(|| self.err("invalid unicode scalar"))?;
                                    out.push(ch);
                                }
                            }
                            _ => return Err(self.err("invalid escape character")),
                        }
                        chunk_start = self.pos;
                    }
                    0x00..=0x1F => {
                        return Err(self.err("unescaped control character in JSON string"));
                    }
                    _ => {
                        self.pos += 1;
                    }
                }
            }
            Err(self.err("unterminated string"))
        }

        fn parse_number(&mut self) -> Result<JsonValue, StrikeError> {
            let start = self.pos;
            let negative = if self.peek() == Some(b'-') {
                self.pos += 1;
                true
            } else {
                false
            };
            match self.peek() {
                Some(b'0') => {
                    self.pos += 1;
                    if matches!(self.peek(), Some(b'0'..=b'9')) {
                        return Err(self.err("leading zeros not permitted in JSON number"));
                    }
                }
                Some(b'1'..=b'9') => {
                    self.pos += 1;
                    while matches!(self.peek(), Some(b'0'..=b'9')) {
                        self.pos += 1;
                    }
                }
                _ => return Err(self.err("expected digit in number")),
            }
            let mut is_float = false;
            if self.peek() == Some(b'.') {
                is_float = true;
                self.pos += 1;
                if !matches!(self.peek(), Some(b'0'..=b'9')) {
                    return Err(self.err("expected fractional digits"));
                }
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            if matches!(self.peek(), Some(b'e' | b'E')) {
                is_float = true;
                self.pos += 1;
                if matches!(self.peek(), Some(b'+' | b'-')) {
                    self.pos += 1;
                }
                if !matches!(self.peek(), Some(b'0'..=b'9')) {
                    return Err(self.err("expected exponent digits"));
                }
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            let raw = std::str::from_utf8(&self.bytes[start..self.pos])
                .map_err(|_| self.err("invalid UTF-8 in number"))?;
            if !is_float {
                if negative {
                    if raw == "-0" {
                        return Ok(JsonValue::UInt(0));
                    }
                    if let Ok(i) = raw.parse::<i64>() {
                        return Ok(JsonValue::Int(i));
                    }
                } else if let Ok(u) = raw.parse::<u64>() {
                    return Ok(JsonValue::UInt(u));
                }
            }
            let f = raw
                .parse::<f64>()
                .map_err(|_| self.err("invalid float literal"))?;
            if !f.is_finite() {
                return Err(self.err("non-finite float literal"));
            }
            Ok(JsonValue::Float(f))
        }

        fn parse_array(&mut self) -> Result<JsonValue, StrikeError> {
            self.depth += 1;
            if self.depth > MAX_JSON_DEPTH {
                return Err(self.err("JSON nesting depth exceeded"));
            }
            self.pos += 1; // '['
            self.skip_ws();
            let mut items = Vec::new();
            if self.peek() == Some(b']') {
                self.pos += 1;
                self.depth -= 1;
                return Ok(JsonValue::Array(items));
            }
            loop {
                items.push(self.parse_value()?);
                self.skip_ws();
                match self.peek() {
                    Some(b',') => self.pos += 1,
                    Some(b']') => {
                        self.pos += 1;
                        self.depth -= 1;
                        return Ok(JsonValue::Array(items));
                    }
                    _ => return Err(self.err("expected ',' or ']' in array")),
                }
            }
        }

        fn parse_object(&mut self) -> Result<JsonValue, StrikeError> {
            self.depth += 1;
            if self.depth > MAX_JSON_DEPTH {
                return Err(self.err("JSON nesting depth exceeded"));
            }
            self.pos += 1; // '{'
            self.skip_ws();
            let mut map = BTreeMap::new();
            if self.peek() == Some(b'}') {
                self.pos += 1;
                self.depth -= 1;
                return Ok(JsonValue::Object(map));
            }
            loop {
                self.skip_ws();
                let key = self.parse_string()?;
                self.skip_ws();
                if self.peek() != Some(b':') {
                    return Err(self.err("expected ':' after object key"));
                }
                self.pos += 1;
                let value = self.parse_value()?;
                if map.insert(key.clone(), value).is_some() {
                    return Err(self.err(format!("duplicate JSON object key '{key}'")));
                }
                self.skip_ws();
                match self.peek() {
                    Some(b',') => self.pos += 1,
                    Some(b'}') => {
                        self.pos += 1;
                        self.depth -= 1;
                        return Ok(JsonValue::Object(map));
                    }
                    _ => return Err(self.err("expected ',' or '}' in object")),
                }
            }
        }
    }

    /// Parses a strict RFC 8259 JSON string, rejecting duplicate keys and trailing tokens.
    pub fn parse_json_str(input: &str) -> Result<JsonValue, StrikeError> {
        let mut parser = Parser::new(input);
        let value = parser.parse_value()?;
        parser.skip_ws();
        if parser.pos != parser.bytes.len() {
            return Err(parser.err("trailing data after JSON value"));
        }
        Ok(value)
    }

    /// Converts any `serde::Serialize` value into [`JsonValue`].
    pub fn to_json_value<T: Serialize>(value: &T) -> Result<JsonValue, StrikeError> {
        value
            .serialize(ValueSerializer)
            .map_err(|e| StrikeError::InvalidRequest { reason: e.0 })
    }

    /// Converts a [`JsonValue`] into any `serde::DeserializeOwned` value.
    pub fn from_json_value<T: DeserializeOwned>(value: JsonValue) -> Result<T, StrikeError> {
        T::deserialize(ValueDeserializer(value))
            .map_err(|e| StrikeError::InvalidRequest { reason: e.0 })
    }

    /// Encodes `value` into single-line RFC 8785 canonical JSON.
    pub fn to_canonical_json_string<T: Serialize>(value: &T) -> Result<String, StrikeError> {
        let jv = to_json_value(value)?;
        let mut out = String::new();
        write_canonical_value(&jv, &mut out)?;
        Ok(out)
    }

    /// Decodes a strict RFC 8259 JSON string directly into `T`.
    pub fn from_json_str<T: DeserializeOwned>(input: &str) -> Result<T, StrikeError> {
        let jv = parse_json_str(input)?;
        from_json_value(jv)
    }

    // ---- Pure-Rust FIPS 180-4 SHA-256 ----

    const SHA256_K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];

    /// Computes a FIPS 180-4 SHA-256 digest over `data`.
    pub fn sha256(data: &[u8]) -> [u8; 32] {
        let mut h: [u32; 8] = [
            0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
            0x5be0cd19,
        ];

        let bit_len = (data.len() as u64).wrapping_mul(8);
        let mut padded = Vec::with_capacity((data.len() + 9).div_ceil(64) * 64);
        padded.extend_from_slice(data);
        padded.push(0x80);
        while (padded.len() % 64) != 56 {
            padded.push(0);
        }
        padded.extend_from_slice(&bit_len.to_be_bytes());

        for chunk in padded.as_chunks::<64>().0 {
            let mut w = [0u32; 64];
            for i in 0..16 {
                w[i] = u32::from_be_bytes([
                    chunk[4 * i],
                    chunk[4 * i + 1],
                    chunk[4 * i + 2],
                    chunk[4 * i + 3],
                ]);
            }
            for i in 16..64 {
                let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
                let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
                w[i] = w[i - 16]
                    .wrapping_add(s0)
                    .wrapping_add(w[i - 7])
                    .wrapping_add(s1);
            }

            let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
            for i in 0..64 {
                let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
                let ch = (e & f) ^ ((!e) & g);
                let temp1 = hh
                    .wrapping_add(s1)
                    .wrapping_add(ch)
                    .wrapping_add(SHA256_K[i])
                    .wrapping_add(w[i]);
                let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
                let maj = (a & b) ^ (a & c) ^ (b & c);
                let temp2 = s0.wrapping_add(maj);

                hh = g;
                g = f;
                f = e;
                e = d.wrapping_add(temp1);
                d = c;
                c = b;
                b = a;
                a = temp1.wrapping_add(temp2);
            }

            h[0] = h[0].wrapping_add(a);
            h[1] = h[1].wrapping_add(b);
            h[2] = h[2].wrapping_add(c);
            h[3] = h[3].wrapping_add(d);
            h[4] = h[4].wrapping_add(e);
            h[5] = h[5].wrapping_add(f);
            h[6] = h[6].wrapping_add(g);
            h[7] = h[7].wrapping_add(hh);
        }

        let mut out = [0u8; 32];
        for (i, word) in h.iter().enumerate() {
            out[4 * i..4 * i + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }

    /// Computes lowercase 64-character hexadecimal SHA-256 over `data`.
    pub fn sha256_hex(data: &[u8]) -> String {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let digest = sha256(data);
        let mut s = String::with_capacity(64);
        for b in digest {
            s.push(HEX[(b >> 4) as usize] as char);
            s.push(HEX[(b & 0x0f) as usize] as char);
        }
        s
    }

    /// Computes the deterministic SHA-256 hex digest of a value's RFC 8785 canonical JSON form.
    pub fn canonical_request_hash<T: Serialize>(value: &T) -> Result<String, StrikeError> {
        let canonical = to_canonical_json_string(value)?;
        Ok(sha256_hex(canonical.as_bytes()))
    }

    /// Rejects symlinks on an existing filesystem path.
    pub(crate) fn reject_symlink(path: &Path) -> Result<(), StrikeError> {
        match fs::symlink_metadata(path) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    return Err(StrikeError::PolicyRefused {
                        category: "filesystem".into(),
                        reason: format!("refusing symlink path '{}'", path.display()),
                    });
                }
                Ok(())
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(err) => Err(StrikeError::StorageIo {
                operation: "symlink_metadata".into(),
                detail: err.to_string(),
            }),
        }
    }

    /// Writes `bytes` to a sibling temp file, fsyncs, closes, and atomically replaces `path`.
    pub(crate) fn atomic_write_bytes(path: &Path, bytes: &[u8]) -> Result<(), StrikeError> {
        reject_symlink(path)?;
        let parent = path.parent().ok_or_else(|| StrikeError::InvalidRequest {
            reason: format!("path '{}' has no parent directory", path.display()),
        })?;
        fs::create_dir_all(parent).map_err(|e| StrikeError::StorageIo {
            operation: "create_dir_all".into(),
            detail: e.to_string(),
        })?;
        reject_symlink(parent)?;

        let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let file_name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("ledger");
        let tmp_path = parent.join(format!(".{file_name}.tmp.{}.{seq}", std::process::id()));

        let write_result = (|| -> std::io::Result<()> {
            let mut tmp = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&tmp_path)?;
            tmp.write_all(bytes)?;
            tmp.sync_all()?;
            drop(tmp);
            fs::rename(&tmp_path, path)?;
            Ok(())
        })();

        if let Err(err) = write_result {
            let _ = fs::remove_file(&tmp_path);
            return Err(StrikeError::StorageIo {
                operation: "atomic_write".into(),
                detail: err.to_string(),
            });
        }
        Ok(())
    }
}

use json_codec::{
    JsonValue, atomic_write_bytes, canonical_request_hash, from_json_str, reject_symlink,
    to_canonical_json_string,
};

// ============================================================================
// 1. IdempotencyLedger
// ============================================================================

/// Lifecycle state of an idempotency reservation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IdempotencyStatus {
    Reserved,
    Running,
    Completed,
}

/// Decision returned by [`IdempotencyLedger::reserve`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IdempotencyOutcome<R> {
    /// Caller acquired exclusive execution ownership for this idempotency key.
    New { reservation_id: String },
    /// Another caller currently owns execution; caller may await completion via [`IdempotencyLedger::join`].
    Join {
        reservation_id: String,
        transaction_id: Option<String>,
    },
    /// Completed response is replayed verbatim from cache.
    Replay { response: R },
    /// Same `(scope, key)` was submitted with a different canonical request hash.
    Conflict {
        stored_hash: String,
        provided_hash: String,
    },
    /// Original owner crashed, timed out, or shut down before finalizing; caller must reconcile.
    OwnerLost {
        reservation_id: String,
        reason: String,
    },
}

/// Terminal outcome delivered to callers waiting inside [`IdempotencyLedger::join`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IdempotencyJoinResult<R> {
    Completed(R),
    OwnerLost { reason: String },
}

/// Bounds and TTL configuration for [`IdempotencyLedger`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IdempotencyConfig {
    pub max_records: usize,
    pub max_result_bytes: usize,
    pub ttl: Duration,
    pub join_poll_interval: Duration,
}

impl Default for IdempotencyConfig {
    fn default() -> Self {
        Self {
            max_records: 1024,
            max_result_bytes: 1024 * 1024,
            ttl: Duration::from_secs(300),
            join_poll_interval: Duration::from_millis(10),
        }
    }
}

/// Diagnostics snapshot for [`IdempotencyLedger`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IdempotencyDiagnostics {
    pub records: usize,
    pub reserved: usize,
    pub running: usize,
    pub completed: usize,
    pub owner_lost: usize,
    pub completed_bytes: usize,
    pub closed: bool,
}

#[derive(Debug, Clone)]
enum StoredTerminal<R> {
    Response { response: R, bytes: usize },
    OwnerLost { reason: String },
}

#[derive(Debug, Clone)]
struct IdempotencyEntry<R> {
    scope: String,
    key: String,
    request_hash: String,
    reservation_id: String,
    transaction_id: Option<String>,
    status: IdempotencyStatus,
    terminal: Option<StoredTerminal<R>>,
    expires_at: Instant,
}

struct IdempotencyInner<R> {
    config: IdempotencyConfig,
    by_scoped_key: HashMap<(String, String), IdempotencyEntry<R>>,
    key_by_reservation: HashMap<String, (String, String)>,
    next_res_id: u64,
    closed: bool,
}

/// Thread-safe mutation idempotency ledger (`Reserved | Running | Completed` ->
/// `New | Join | Replay | Conflict | OwnerLost`) with Condvar joiner fan-out and
/// RFC 8785 canonical request hashing.
pub struct IdempotencyLedger<R> {
    inner: Arc<(Mutex<IdempotencyInner<R>>, Condvar)>,
}

impl<R> Clone for IdempotencyLedger<R> {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}

impl<R: Clone> Default for IdempotencyLedger<R> {
    fn default() -> Self {
        Self::new(IdempotencyConfig::default())
    }
}

impl<R: Clone> IdempotencyLedger<R> {
    /// Creates a new bounded [`IdempotencyLedger`].
    pub fn new(config: IdempotencyConfig) -> Self {
        let inner = IdempotencyInner {
            config,
            by_scoped_key: HashMap::new(),
            key_by_reservation: HashMap::new(),
            next_res_id: 1,
            closed: false,
        };
        Self {
            inner: Arc::new((Mutex::new(inner), Condvar::new())),
        }
    }

    /// Reserves an idempotency key after computing its RFC 8785 canonical request hash.
    pub fn reserve_canonical<Req: Serialize>(
        &self,
        scope: &str,
        key: &str,
        request: &Req,
        now: Instant,
    ) -> Result<IdempotencyOutcome<R>, StrikeError> {
        let hash = canonical_request_hash(request)?;
        self.reserve(scope, key, &hash, now)
    }

    /// Reserves `(scope, key)` bound to `canonical_hash`.
    pub fn reserve(
        &self,
        scope: &str,
        key: &str,
        canonical_hash: &str,
        now: Instant,
    ) -> Result<IdempotencyOutcome<R>, StrikeError> {
        if scope.trim().is_empty() || key.trim().is_empty() || canonical_hash.trim().is_empty() {
            return Err(StrikeError::InvalidRequest {
                reason: "scope, key, and canonical_hash must be non-empty".into(),
            });
        }
        let (lock, cvar) = &*self.inner;
        let mut inner = lock.lock().unwrap_or_else(|e| e.into_inner());
        if inner.closed {
            return Err(StrikeError::ServiceUnavailable {
                service: "idempotency_ledger".into(),
                reason: "ledger is shut down".into(),
            });
        }
        let tombstoned = inner.cleanup_expired_locked(now);
        if tombstoned > 0 {
            cvar.notify_all();
        }

        let composite = (scope.to_owned(), key.to_owned());
        if let Some(existing) = inner.by_scoped_key.get(&composite) {
            if existing.request_hash != canonical_hash {
                return Ok(IdempotencyOutcome::Conflict {
                    stored_hash: existing.request_hash.clone(),
                    provided_hash: canonical_hash.to_owned(),
                });
            }
            return match (&existing.status, &existing.terminal) {
                (IdempotencyStatus::Completed, Some(StoredTerminal::Response { response, .. })) => {
                    Ok(IdempotencyOutcome::Replay {
                        response: response.clone(),
                    })
                }
                (IdempotencyStatus::Completed, Some(StoredTerminal::OwnerLost { reason })) => {
                    Ok(IdempotencyOutcome::OwnerLost {
                        reservation_id: existing.reservation_id.clone(),
                        reason: reason.clone(),
                    })
                }
                _ => Ok(IdempotencyOutcome::Join {
                    reservation_id: existing.reservation_id.clone(),
                    transaction_id: existing.transaction_id.clone(),
                }),
            };
        }

        if inner.by_scoped_key.len() >= inner.config.max_records {
            return Err(StrikeError::QueueFull {
                scope: "idempotency_ledger".into(),
                limit: inner.config.max_records,
            });
        }

        let id = inner.next_res_id;
        inner.next_res_id = inner.next_res_id.saturating_add(1);
        let reservation_id = format!("res-{id}");
        let expires_at = now
            .checked_add(inner.config.ttl)
            .unwrap_or_else(|| now + Duration::from_secs(u32::MAX as u64));
        let entry = IdempotencyEntry {
            scope: scope.to_owned(),
            key: key.to_owned(),
            request_hash: canonical_hash.to_owned(),
            reservation_id: reservation_id.clone(),
            transaction_id: None,
            status: IdempotencyStatus::Reserved,
            terminal: None,
            expires_at,
        };
        inner.by_scoped_key.insert(composite.clone(), entry);
        inner
            .key_by_reservation
            .insert(reservation_id.clone(), composite);
        Ok(IdempotencyOutcome::New { reservation_id })
    }

    /// Transitions a `Reserved` record to `Running` with `transaction_id`.
    pub fn mark_running(
        &self,
        reservation_id: &str,
        transaction_id: impl Into<String>,
    ) -> Result<(), StrikeError> {
        let tx_id = transaction_id.into();
        let (lock, cvar) = &*self.inner;
        let mut inner = lock.lock().unwrap_or_else(|e| e.into_inner());
        let composite = inner
            .key_by_reservation
            .get(reservation_id)
            .cloned()
            .ok_or_else(|| StrikeError::NotFound {
                entity: "idempotency_reservation".into(),
                id: reservation_id.to_owned(),
            })?;
        let entry =
            inner
                .by_scoped_key
                .get_mut(&composite)
                .ok_or_else(|| StrikeError::NotFound {
                    entity: "idempotency_reservation".into(),
                    id: reservation_id.to_owned(),
                })?;

        match entry.status {
            IdempotencyStatus::Reserved => {
                entry.status = IdempotencyStatus::Running;
                entry.transaction_id = Some(tx_id);
                cvar.notify_all();
                Ok(())
            }
            IdempotencyStatus::Running => {
                if entry.transaction_id.as_deref() == Some(tx_id.as_str()) {
                    Ok(())
                } else {
                    Err(StrikeError::InvalidTransition {
                        entity: "idempotency_reservation".into(),
                        from: "running".into(),
                        to: "running(different_transaction_id)".into(),
                    })
                }
            }
            IdempotencyStatus::Completed => Err(StrikeError::InvalidTransition {
                entity: "idempotency_reservation".into(),
                from: "completed".into(),
                to: "running".into(),
            }),
        }
    }

    /// Finalizes a reservation with `response` and wakes all waiting joiners.
    pub fn complete(
        &self,
        reservation_id: &str,
        response: R,
        encoded_bytes: usize,
        now: Instant,
    ) -> Result<(), StrikeError> {
        let (lock, cvar) = &*self.inner;
        let mut inner = lock.lock().unwrap_or_else(|e| e.into_inner());
        if encoded_bytes > inner.config.max_result_bytes {
            return Err(StrikeError::BudgetExceeded {
                metric: "idempotency_result_bytes".into(),
                requested: encoded_bytes as u64,
                limit: inner.config.max_result_bytes as u64,
            });
        }
        let composite = inner
            .key_by_reservation
            .get(reservation_id)
            .cloned()
            .ok_or_else(|| StrikeError::NotFound {
                entity: "idempotency_reservation".into(),
                id: reservation_id.to_owned(),
            })?;
        let ttl = inner.config.ttl;
        let entry =
            inner
                .by_scoped_key
                .get_mut(&composite)
                .ok_or_else(|| StrikeError::NotFound {
                    entity: "idempotency_reservation".into(),
                    id: reservation_id.to_owned(),
                })?;

        if entry.status == IdempotencyStatus::Completed {
            return Err(StrikeError::InvalidTransition {
                entity: "idempotency_reservation".into(),
                from: "completed".into(),
                to: "completed".into(),
            });
        }
        entry.status = IdempotencyStatus::Completed;
        entry.terminal = Some(StoredTerminal::Response {
            response,
            bytes: encoded_bytes,
        });
        entry.expires_at = now
            .checked_add(ttl)
            .unwrap_or_else(|| now + Duration::from_secs(u32::MAX as u64));
        cvar.notify_all();
        Ok(())
    }

    /// Records an `OwnerLost` tombstone on an unfinished reservation and wakes all joiners.
    pub fn mark_owner_lost(
        &self,
        reservation_id: &str,
        reason: impl Into<String>,
        now: Instant,
    ) -> Result<(), StrikeError> {
        let reason = reason.into();
        let (lock, cvar) = &*self.inner;
        let mut inner = lock.lock().unwrap_or_else(|e| e.into_inner());
        let composite = inner
            .key_by_reservation
            .get(reservation_id)
            .cloned()
            .ok_or_else(|| StrikeError::NotFound {
                entity: "idempotency_reservation".into(),
                id: reservation_id.to_owned(),
            })?;
        let ttl = inner.config.ttl;
        let entry =
            inner
                .by_scoped_key
                .get_mut(&composite)
                .ok_or_else(|| StrikeError::NotFound {
                    entity: "idempotency_reservation".into(),
                    id: reservation_id.to_owned(),
                })?;

        if entry.status == IdempotencyStatus::Completed {
            return Ok(());
        }
        entry.status = IdempotencyStatus::Completed;
        entry.terminal = Some(StoredTerminal::OwnerLost { reason });
        entry.expires_at = now
            .checked_add(ttl)
            .unwrap_or_else(|| now + Duration::from_secs(u32::MAX as u64));
        cvar.notify_all();
        Ok(())
    }

    /// Blocks a duplicate caller until the owning reservation completes, loses its owner,
    /// or `timeout` expires.
    pub fn join(
        &self,
        reservation_id: &str,
        timeout: Duration,
    ) -> Result<IdempotencyJoinResult<R>, StrikeError> {
        let started = Instant::now();
        let deadline = started
            .checked_add(timeout)
            .unwrap_or_else(|| started + Duration::from_secs(u32::MAX as u64));
        let (lock, cvar) = &*self.inner;
        let mut inner = lock.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            let now = Instant::now();
            inner.cleanup_expired_locked(now);
            let composite = inner
                .key_by_reservation
                .get(reservation_id)
                .cloned()
                .ok_or_else(|| StrikeError::NotFound {
                    entity: "idempotency_reservation".into(),
                    id: reservation_id.to_owned(),
                })?;
            let entry =
                inner
                    .by_scoped_key
                    .get(&composite)
                    .ok_or_else(|| StrikeError::NotFound {
                        entity: "idempotency_reservation".into(),
                        id: reservation_id.to_owned(),
                    })?;

            if entry.status == IdempotencyStatus::Completed {
                return match &entry.terminal {
                    Some(StoredTerminal::Response { response, .. }) => {
                        Ok(IdempotencyJoinResult::Completed(response.clone()))
                    }
                    Some(StoredTerminal::OwnerLost { reason }) => {
                        Ok(IdempotencyJoinResult::OwnerLost {
                            reason: reason.clone(),
                        })
                    }
                    None => Err(StrikeError::Internal {
                        detail: "completed idempotency record missing terminal payload".into(),
                    }),
                };
            }
            if now >= deadline {
                return Err(StrikeError::DeadlineExceeded {
                    elapsed_ms: now.saturating_duration_since(started).as_millis() as u64,
                    deadline_ms: timeout.as_millis() as u64,
                });
            }
            let remaining = deadline.saturating_duration_since(now);
            let wait_for = remaining.min(inner.config.join_poll_interval);
            let (guard, _) = cvar
                .wait_timeout(inner, wait_for)
                .unwrap_or_else(|e| e.into_inner());
            inner = guard;
        }
    }

    /// Expires completed entries past TTL and converts expired active entries into
    /// `OwnerLost` tombstones so duplicate retries never blindly re-dispatch.
    pub fn expire(&self, now: Instant) -> usize {
        let (lock, cvar) = &*self.inner;
        let mut inner = lock.lock().unwrap_or_else(|e| e.into_inner());
        let affected = inner.cleanup_expired_locked(now);
        if affected > 0 {
            cvar.notify_all();
        }
        affected
    }

    /// Tombstones all unfinished reservations with `OwnerLost`, wakes joiners, and closes admission.
    pub fn shutdown(&self, reason: impl Into<String>, now: Instant) -> usize {
        let reason = reason.into();
        let (lock, cvar) = &*self.inner;
        let mut inner = lock.lock().unwrap_or_else(|e| e.into_inner());
        let ttl = inner.config.ttl;
        let expiry = now
            .checked_add(ttl)
            .unwrap_or_else(|| now + Duration::from_secs(u32::MAX as u64));
        let mut tombstoned = 0usize;
        for entry in inner.by_scoped_key.values_mut() {
            if entry.status != IdempotencyStatus::Completed {
                entry.status = IdempotencyStatus::Completed;
                entry.terminal = Some(StoredTerminal::OwnerLost {
                    reason: reason.clone(),
                });
                entry.expires_at = expiry;
                tombstoned += 1;
            }
        }
        inner.closed = true;
        cvar.notify_all();
        tombstoned
    }

    /// Returns a point-in-time diagnostics summary.
    pub fn diagnostics(&self) -> IdempotencyDiagnostics {
        let (lock, _) = &*self.inner;
        let inner = lock.lock().unwrap_or_else(|e| e.into_inner());
        let mut reserved = 0;
        let mut running = 0;
        let mut completed = 0;
        let mut owner_lost = 0;
        let mut completed_bytes = 0;
        for entry in inner.by_scoped_key.values() {
            match (&entry.status, &entry.terminal) {
                (IdempotencyStatus::Reserved, _) => reserved += 1,
                (IdempotencyStatus::Running, _) => running += 1,
                (IdempotencyStatus::Completed, Some(StoredTerminal::OwnerLost { .. })) => {
                    owner_lost += 1;
                }
                (IdempotencyStatus::Completed, Some(StoredTerminal::Response { bytes, .. })) => {
                    completed += 1;
                    completed_bytes += *bytes;
                }
                (IdempotencyStatus::Completed, None) => completed += 1,
            }
        }
        IdempotencyDiagnostics {
            records: inner.by_scoped_key.len(),
            reserved,
            running,
            completed,
            owner_lost,
            completed_bytes,
            closed: inner.closed,
        }
    }
}

impl<R> IdempotencyInner<R> {
    fn cleanup_expired_locked(&mut self, now: Instant) -> usize {
        let mut remove_keys = Vec::new();
        let mut tombstoned = 0usize;
        let ttl = self.config.ttl;
        for (composite, entry) in &mut self.by_scoped_key {
            if entry.expires_at > now {
                continue;
            }
            if entry.status == IdempotencyStatus::Completed {
                remove_keys.push((composite.clone(), entry.reservation_id.clone()));
            } else {
                // Active reservation timed out without finalizing: turn into OwnerLost tombstone!
                entry.status = IdempotencyStatus::Completed;
                entry.terminal = Some(StoredTerminal::OwnerLost {
                    reason: format!(
                        "owner for ({}:{}) timed out while {:?}",
                        entry.scope, entry.key, entry.status
                    ),
                });
                entry.expires_at = now
                    .checked_add(ttl)
                    .unwrap_or_else(|| now + Duration::from_secs(u32::MAX as u64));
                tombstoned += 1;
            }
        }
        let removed = remove_keys.len();
        for (composite, res_id) in remove_keys {
            self.by_scoped_key.remove(&composite);
            self.key_by_reservation.remove(&res_id);
        }
        removed + tombstoned
    }
}

// ============================================================================
// 2. RequestLedger<K, M, R> (128-Record / 1 MiB Byte-Budgeted, Image-First)
// ============================================================================

/// Default maximum retained request receipt records.
pub const REQUEST_LEDGER_MAX_RECORDS: usize = 128;
/// Default maximum retained byte budget (`1 MiB`).
pub const REQUEST_LEDGER_MAX_BYTES: usize = 1024 * 1024;

/// State of a tracked request receipt inside [`RequestLedger`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RequestEntryState<R> {
    Pending,
    Settled(R),
}

impl<R> RequestEntryState<R> {
    pub const fn is_pending(&self) -> bool {
        matches!(self, Self::Pending)
    }
}

/// Outcome returned by [`RequestLedger::reserve`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RequestReserveOutcome<R> {
    /// New pending request admitted and recorded.
    Reserved,
    /// Existing identical request matched; returns current state and optional attachment bytes.
    Existing {
        state: RequestEntryState<R>,
        attachment: Option<Vec<u8>>,
    },
    /// Key exists with a different canonical mutation payload.
    Conflict,
    /// Key is absent and at or below the monotonic high watermark (permanently retired).
    Retired,
}

struct RequestEntry<K, M, R> {
    key: K,
    mutation: Option<M>,
    state: RequestEntryState<R>,
    metadata_bytes: usize,
    attachment: Option<Vec<u8>>,
}

impl<K, M, R> RequestEntry<K, M, R> {
    fn attachment_bytes(&self) -> usize {
        self.attachment.as_ref().map_or(0, Vec::len)
    }

    fn total_bytes(&self) -> usize {
        self.metadata_bytes.saturating_add(self.attachment_bytes())
    }
}

/// Bounded request/receipt ledger enforcing a 128-record and 1 MiB byte budget with
/// image-first eviction and a monotonic privacy watermark.
pub struct RequestLedger<K, M, R> {
    entries: VecDeque<RequestEntry<K, M, R>>,
    max_records: usize,
    max_bytes: usize,
    watermark: Option<K>,
}

impl<K, M, R> Default for RequestLedger<K, M, R>
where
    K: Ord + Clone,
    M: PartialEq,
    R: Clone,
{
    fn default() -> Self {
        Self::new()
    }
}

impl<K, M, R> RequestLedger<K, M, R>
where
    K: Ord + Clone,
    M: PartialEq,
    R: Clone,
{
    /// Creates a ledger with the default `128`-record and `1 MiB` limits.
    pub fn new() -> Self {
        Self::with_limits(REQUEST_LEDGER_MAX_RECORDS, REQUEST_LEDGER_MAX_BYTES)
    }

    /// Creates a ledger with custom count and byte ceilings.
    pub fn with_limits(max_records: usize, max_bytes: usize) -> Self {
        Self {
            entries: VecDeque::with_capacity(max_records.min(REQUEST_LEDGER_MAX_RECORDS)),
            max_records: max_records.max(1),
            max_bytes: max_bytes.max(1),
            watermark: None,
        }
    }

    /// Number of retained records.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when no records are retained.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Total retained bytes (metadata + attachments).
    pub fn total_bytes(&self) -> usize {
        self.entries.iter().map(RequestEntry::total_bytes).sum()
    }

    /// Total retained attachment (e.g. screenshot image) bytes.
    pub fn attachment_bytes(&self) -> usize {
        self.entries
            .iter()
            .map(RequestEntry::attachment_bytes)
            .sum()
    }

    /// Current monotonic high watermark.
    pub fn watermark(&self) -> Option<&K> {
        self.watermark.as_ref()
    }

    fn position(&self, key: &K) -> Option<usize> {
        self.entries.iter().position(|e| &e.key == key)
    }

    /// Looks up a retained request entry and optional attachment bytes.
    pub fn get(&self, key: &K) -> Option<(&RequestEntryState<R>, Option<&[u8]>)> {
        let idx = self.position(key)?;
        let entry = &self.entries[idx];
        Some((&entry.state, entry.attachment.as_deref()))
    }

    /// Reserves a request slot, checking idempotency, monotonic watermark retirement, and budget.
    pub fn reserve(
        &mut self,
        key: K,
        mutation: M,
        metadata_bytes: usize,
    ) -> Result<RequestReserveOutcome<R>, StrikeError> {
        if let Some(idx) = self.position(&key) {
            let entry = &self.entries[idx];
            if entry.mutation.as_ref() == Some(&mutation) {
                return Ok(RequestReserveOutcome::Existing {
                    state: entry.state.clone(),
                    attachment: entry.attachment.clone(),
                });
            }
            return Ok(RequestReserveOutcome::Conflict);
        }

        if self.watermark.as_ref().is_some_and(|w| key <= *w) {
            return Ok(RequestReserveOutcome::Retired);
        }

        let effective_bytes = metadata_bytes.max(1);
        if effective_bytes > self.max_bytes {
            return Err(StrikeError::BudgetExceeded {
                metric: "request_ledger_bytes".into(),
                requested: effective_bytes as u64,
                limit: self.max_bytes as u64,
            });
        }

        self.watermark = Some(key.clone());
        self.retain(RequestEntry {
            key,
            mutation: Some(mutation),
            state: RequestEntryState::Pending,
            metadata_bytes: effective_bytes,
            attachment: None,
        });
        Ok(RequestReserveOutcome::Reserved)
    }

    /// Settles a pending request with its final receipt and optional evictable attachment.
    ///
    /// A late settlement for an evicted key returns `Ok(false)` and never resurrects it.
    pub fn settle(
        &mut self,
        key: &K,
        receipt: R,
        receipt_metadata_bytes: usize,
        attachment: Option<Vec<u8>>,
    ) -> Result<bool, StrikeError> {
        let Some(idx) = self.position(key) else {
            return Ok(false);
        };
        if !self.entries[idx].state.is_pending() {
            return Ok(false);
        }
        let effective_bytes = receipt_metadata_bytes.max(1);
        if effective_bytes > self.max_bytes {
            return Err(StrikeError::BudgetExceeded {
                metric: "request_ledger_bytes".into(),
                requested: effective_bytes as u64,
                limit: self.max_bytes as u64,
            });
        }
        let mut entry = self.entries.remove(idx).unwrap();
        entry.state = RequestEntryState::Settled(receipt);
        entry.metadata_bytes = effective_bytes;
        entry.attachment = attachment;
        self.retain(entry);
        Ok(true)
    }

    /// Immediately drops all retained image/attachment buffers while preserving receipt metadata.
    pub fn discard_attachments(&mut self) -> usize {
        let mut freed = 0usize;
        for entry in &mut self.entries {
            if let Some(img) = entry.attachment.take() {
                freed = freed.saturating_add(img.len());
            }
        }
        freed
    }

    /// Privacy revocation hook: purges all cached attachments and sensitive pending mutations
    /// while preserving the monotonic `watermark` so revoked keys stay permanently retired.
    pub fn revoke_privacy(&mut self) {
        self.discard_attachments();
        self.entries.retain_mut(|entry| {
            if entry.state.is_pending() {
                false
            } else {
                entry.mutation = None;
                true
            }
        });
    }

    fn retain(&mut self, mut incoming: RequestEntry<K, M, R>) {
        if self.entries.len() >= self.max_records {
            self.entries.pop_front();
        }
        let mut bytes = self.total_bytes().saturating_add(incoming.total_bytes());

        // Pass 1 (Image-first eviction): evict oldest attachments first, including incoming if needed,
        // before evicting any receipt metadata record.
        for candidate in self
            .entries
            .iter_mut()
            .chain(std::iter::once(&mut incoming))
        {
            if bytes <= self.max_bytes {
                break;
            }
            if let Some(img) = candidate.attachment.take() {
                bytes = bytes.saturating_sub(img.len());
            }
        }

        // Pass 2 (Record eviction): if metadata alone still exceeds max_bytes, pop oldest records.
        while bytes > self.max_bytes {
            if let Some(oldest) = self.entries.pop_front() {
                bytes = bytes.saturating_sub(oldest.total_bytes());
            } else {
                break;
            }
        }

        self.entries.push_back(incoming);
    }
}

// ============================================================================
// Internal Checksummed JSON WAL Infrastructure
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
struct WalFrame<Op> {
    #[serde(with = "serde_decimal")]
    seq: u64,
    checksum: String,
    op: Op,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct SnapshotEnvelope<State> {
    schema_version: u8,
    #[serde(with = "serde_decimal")]
    wal_seq: u64,
    checksum: String,
    state: State,
}

#[derive(Debug)]
struct JsonWalFiles {
    wal_path: PathBuf,
    snapshot_path: PathBuf,
    wal_file: File,
}

impl JsonWalFiles {
    fn open_dir(dir: &Path, stem: &str) -> Result<(PathBuf, PathBuf), StrikeError> {
        fs::create_dir_all(dir).map_err(|e| StrikeError::StorageIo {
            operation: "create_dir_all".into(),
            detail: e.to_string(),
        })?;
        reject_symlink(dir)?;
        let wal_path = dir.join(format!("{stem}.wal.jsonl"));
        let snapshot_path = dir.join(format!("{stem}.snapshot.json"));
        reject_symlink(&wal_path)?;
        reject_symlink(&snapshot_path)?;
        Ok((wal_path, snapshot_path))
    }

    fn load_snapshot<S: Serialize + DeserializeOwned>(
        snapshot_path: &Path,
    ) -> Result<Option<(u64, S)>, StrikeError> {
        if !snapshot_path.exists() {
            return Ok(None);
        }
        let raw = fs::read_to_string(snapshot_path).map_err(|e| StrikeError::StorageIo {
            operation: "read_snapshot".into(),
            detail: e.to_string(),
        })?;
        let env: SnapshotEnvelope<S> =
            from_json_str(&raw).map_err(|e| StrikeError::StorageCorrupt {
                path: snapshot_path.display().to_string(),
                detail: e.to_string(),
            })?;
        if env.schema_version != 1 {
            return Err(StrikeError::StorageCorrupt {
                path: snapshot_path.display().to_string(),
                detail: format!("unsupported snapshot schema version {}", env.schema_version),
            });
        }
        let expected = canonical_request_hash(&env.state)?;
        if env.checksum != expected {
            return Err(StrikeError::StorageCorrupt {
                path: snapshot_path.display().to_string(),
                detail: "snapshot SHA-256 checksum mismatch".into(),
            });
        }
        Ok(Some((env.wal_seq, env.state)))
    }

    fn replay_wal<Op: Serialize + DeserializeOwned>(
        wal_path: &Path,
        min_seq_exclusive: u64,
        mut apply: impl FnMut(Op),
    ) -> Result<u64, StrikeError> {
        let mut last_seq = min_seq_exclusive;
        if !wal_path.exists() {
            return Ok(last_seq);
        }
        let file = File::open(wal_path).map_err(|e| StrikeError::StorageIo {
            operation: "open_wal".into(),
            detail: e.to_string(),
        })?;
        let mut reader = BufReader::new(file);
        let mut valid_len = 0u64;
        let mut buf = String::new();
        let mut line_no = 0usize;
        let mut truncated_tail = false;

        loop {
            buf.clear();
            let read = reader
                .read_line(&mut buf)
                .map_err(|e| StrikeError::StorageIo {
                    operation: "read_wal".into(),
                    detail: e.to_string(),
                })?;
            if read == 0 {
                break;
            }
            line_no += 1;
            let ended_with_nl = buf.ends_with('\n');
            let trimmed = buf.trim();
            if trimmed.is_empty() {
                valid_len += read as u64;
                continue;
            }
            let parsed = from_json_str::<WalFrame<Op>>(trimmed);
            match parsed {
                Ok(frame) => {
                    let expected = canonical_request_hash(&frame.op)?;
                    if frame.checksum != expected {
                        if !ended_with_nl {
                            truncated_tail = true;
                            break;
                        }
                        return Err(StrikeError::StorageCorrupt {
                            path: wal_path.display().to_string(),
                            detail: format!("WAL checksum mismatch at line {line_no}"),
                        });
                    }
                    if frame.seq > last_seq {
                        last_seq = frame.seq;
                        apply(frame.op);
                    }
                    valid_len += read as u64;
                }
                Err(err) => {
                    if !ended_with_nl {
                        // Torn partial tail from an interrupted crash write — truncate safely.
                        truncated_tail = true;
                        break;
                    }
                    return Err(StrikeError::StorageCorrupt {
                        path: wal_path.display().to_string(),
                        detail: format!("corrupt WAL frame at line {line_no}: {err}"),
                    });
                }
            }
        }

        if truncated_tail {
            let f = OpenOptions::new().write(true).open(wal_path).map_err(|e| {
                StrikeError::StorageIo {
                    operation: "truncate_torn_wal".into(),
                    detail: e.to_string(),
                }
            })?;
            f.set_len(valid_len).map_err(|e| StrikeError::StorageIo {
                operation: "set_len_wal".into(),
                detail: e.to_string(),
            })?;
            f.sync_all().map_err(|e| StrikeError::StorageIo {
                operation: "sync_wal".into(),
                detail: e.to_string(),
            })?;
        }
        Ok(last_seq)
    }

    fn open_append(wal_path: PathBuf, snapshot_path: PathBuf) -> Result<Self, StrikeError> {
        let wal_file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&wal_path)
            .map_err(|e| StrikeError::StorageIo {
                operation: "open_wal_append".into(),
                detail: e.to_string(),
            })?;
        Ok(Self {
            wal_path,
            snapshot_path,
            wal_file,
        })
    }

    fn append_op<Op: Serialize>(&mut self, seq: u64, op: &Op) -> Result<(), StrikeError> {
        let checksum = canonical_request_hash(op)?;
        let frame = WalFrame { seq, checksum, op };
        let mut line = to_canonical_json_string(&frame)?;
        line.push('\n');
        self.wal_file
            .write_all(line.as_bytes())
            .map_err(|e| StrikeError::StorageIo {
                operation: "wal_write".into(),
                detail: e.to_string(),
            })?;
        self.wal_file
            .sync_data()
            .map_err(|e| StrikeError::StorageIo {
                operation: "wal_sync".into(),
                detail: e.to_string(),
            })?;
        Ok(())
    }

    fn compact<S: Serialize>(&mut self, wal_seq: u64, state: &S) -> Result<(), StrikeError> {
        let checksum = canonical_request_hash(state)?;
        let env = SnapshotEnvelope {
            schema_version: 1,
            wal_seq,
            checksum,
            state,
        };
        let encoded = to_canonical_json_string(&env)?;
        atomic_write_bytes(&self.snapshot_path, encoded.as_bytes())?;

        // Truncate WAL now that snapshot is durably committed on disk.
        let truncated = OpenOptions::new()
            .write(true)
            .truncate(true)
            .create(true)
            .open(&self.wal_path)
            .map_err(|e| StrikeError::StorageIo {
                operation: "wal_truncate".into(),
                detail: e.to_string(),
            })?;
        truncated.sync_all().map_err(|e| StrikeError::StorageIo {
            operation: "wal_truncate_sync".into(),
            detail: e.to_string(),
        })?;
        drop(truncated);
        self.wal_file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.wal_path)
            .map_err(|e| StrikeError::StorageIo {
                operation: "reopen_wal".into(),
                detail: e.to_string(),
            })?;
        Ok(())
    }
}

// ============================================================================
// 3. Crash-Safe CAS ActionLedger
// ============================================================================

/// Authorization and dispatch lifecycle state for a recorded action.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActionState {
    Pending,
    Authorized,
    Dispatching,
    Completed,
    Unknown,
    Denied,
}

impl ActionState {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::Authorized => "authorized",
            Self::Dispatching => "dispatching",
            Self::Completed => "completed",
            Self::Unknown => "unknown",
            Self::Denied => "denied",
        }
    }

    pub const fn is_terminal(self) -> bool {
        matches!(self, Self::Completed | Self::Unknown | Self::Denied)
    }

    pub const fn can_transition_to(self, next: Self) -> bool {
        matches!(
            (self, next),
            (Self::Pending, Self::Authorized | Self::Denied)
                | (Self::Authorized, Self::Dispatching | Self::Denied)
                | (Self::Dispatching, Self::Completed | Self::Unknown)
        )
    }
}

/// Durable CAS-versioned record of one authorized/dispatched action.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ActionRecord {
    pub action_id: String,
    pub task_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step_id: Option<String>,
    pub tool_name: String,
    pub canonical_args_hash: String,
    pub epoch: ExecutionEpoch,
    pub state: ActionState,
    #[serde(with = "serde_decimal")]
    pub revision: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub outcome: Option<JsonValue>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    #[serde(with = "serde_decimal")]
    pub created_at_ms: u64,
    #[serde(with = "serde_decimal")]
    pub updated_at_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
enum ActionWalOp {
    Upsert(ActionRecord),
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct ActionLedgerSnapshot {
    records: BTreeMap<String, ActionRecord>,
}

/// Crash-safe optimistic-CAS ledger tracking action lifecycle
/// (`Pending -> Authorized -> Dispatching -> Completed | Unknown | Denied`)
/// with checksummed JSON WAL + atomic snapshot persistence and startup recovery.
#[derive(Debug)]
pub struct ActionLedger {
    records: BTreeMap<String, ActionRecord>,
    wal_seq: u64,
    storage: Option<JsonWalFiles>,
}

impl ActionLedger {
    /// Creates an in-memory [`ActionLedger`] (no filesystem backing).
    pub fn in_memory() -> Self {
        Self {
            records: BTreeMap::new(),
            wal_seq: 0,
            storage: None,
        }
    }

    /// Opens or creates a crash-safe JSON WAL [`ActionLedger`] in `dir`.
    pub fn open(dir: impl AsRef<Path>) -> Result<Self, StrikeError> {
        let (wal_path, snapshot_path) = JsonWalFiles::open_dir(dir.as_ref(), "action_ledger")?;
        let (mut wal_seq, mut records) =
            match JsonWalFiles::load_snapshot::<ActionLedgerSnapshot>(&snapshot_path)? {
                Some((seq, snap)) => (seq, snap.records),
                None => (0, BTreeMap::new()),
            };
        wal_seq = JsonWalFiles::replay_wal::<ActionWalOp>(&wal_path, wal_seq, |op| match op {
            ActionWalOp::Upsert(rec) => {
                records.insert(rec.action_id.clone(), rec);
            }
        })?;
        let storage = JsonWalFiles::open_append(wal_path, snapshot_path)?;
        Ok(Self {
            records,
            wal_seq,
            storage: Some(storage),
        })
    }

    fn persist(&mut self, record: &ActionRecord) -> Result<(), StrikeError> {
        self.wal_seq = self.wal_seq.saturating_add(1);
        if let Some(storage) = &mut self.storage {
            storage.append_op(self.wal_seq, &ActionWalOp::Upsert(record.clone()))?;
        }
        self.records
            .insert(record.action_id.clone(), record.clone());
        Ok(())
    }

    /// Creates a new `Pending` action record at `revision = 1`.
    #[allow(clippy::too_many_arguments)]
    pub fn create(
        &mut self,
        action_id: impl Into<String>,
        task_id: impl Into<String>,
        step_id: Option<String>,
        tool_name: impl Into<String>,
        canonical_args_hash: impl Into<String>,
        epoch: ExecutionEpoch,
        now_ms: u64,
    ) -> Result<ActionRecord, StrikeError> {
        let action_id = action_id.into();
        let task_id = task_id.into();
        let tool_name = tool_name.into();
        let canonical_args_hash = canonical_args_hash.into();
        if action_id.trim().is_empty()
            || task_id.trim().is_empty()
            || tool_name.trim().is_empty()
            || canonical_args_hash.trim().is_empty()
        {
            return Err(StrikeError::InvalidRequest {
                reason: "action_id, task_id, tool_name, and canonical_args_hash are required"
                    .into(),
            });
        }
        if self.records.contains_key(&action_id) {
            return Err(StrikeError::AlreadyExists {
                entity: "action".into(),
                id: action_id,
            });
        }
        let rec = ActionRecord {
            action_id,
            task_id,
            step_id,
            tool_name,
            canonical_args_hash,
            epoch,
            state: ActionState::Pending,
            revision: 1,
            outcome: None,
            reason: None,
            created_at_ms: now_ms,
            updated_at_ms: now_ms,
        };
        self.persist(&rec)?;
        Ok(rec)
    }

    /// Transitions `Pending -> Authorized` using optimistic CAS on `expected_revision`.
    pub fn authorize(
        &mut self,
        action_id: &str,
        expected_revision: u64,
        now_ms: u64,
    ) -> Result<ActionRecord, StrikeError> {
        self.transition(
            action_id,
            expected_revision,
            ActionState::Authorized,
            None,
            None,
            now_ms,
        )
    }

    /// Transitions `Pending | Authorized -> Denied` using optimistic CAS on `expected_revision`.
    pub fn deny(
        &mut self,
        action_id: &str,
        expected_revision: u64,
        reason: impl Into<String>,
        now_ms: u64,
    ) -> Result<ActionRecord, StrikeError> {
        self.transition(
            action_id,
            expected_revision,
            ActionState::Denied,
            None,
            Some(reason.into()),
            now_ms,
        )
    }

    /// Write-ahead transitions `Authorized -> Dispatching` after verifying `expected_revision`
    /// AND matching `canonical_args_hash` (preventing post-approval argument tampering).
    pub fn begin_dispatch(
        &mut self,
        action_id: &str,
        expected_revision: u64,
        actual_args_hash: &str,
        now_ms: u64,
    ) -> Result<ActionRecord, StrikeError> {
        let existing = self
            .records
            .get(action_id)
            .ok_or_else(|| StrikeError::NotFound {
                entity: "action".into(),
                id: action_id.to_owned(),
            })?;
        if existing.revision != expected_revision {
            return Err(StrikeError::RevisionConflict {
                entity: "action".into(),
                id: action_id.to_owned(),
                expected_revision,
                actual_revision: existing.revision,
            });
        }
        if existing.canonical_args_hash != actual_args_hash {
            return Err(StrikeError::IdempotencyConflict {
                key: action_id.to_owned(),
                stored_hash: existing.canonical_args_hash.clone(),
                provided_hash: actual_args_hash.to_owned(),
            });
        }
        if matches!(
            existing.state,
            ActionState::Dispatching | ActionState::Unknown
        ) {
            return Err(StrikeError::OutcomeUnknown {
                id: action_id.to_owned(),
                reason: format!("action is already in '{}' state", existing.state.as_str()),
            });
        }
        self.transition(
            action_id,
            expected_revision,
            ActionState::Dispatching,
            None,
            None,
            now_ms,
        )
    }

    /// Transitions `Dispatching -> Completed` with the settled `outcome` payload.
    pub fn complete(
        &mut self,
        action_id: &str,
        expected_revision: u64,
        outcome: JsonValue,
        now_ms: u64,
    ) -> Result<ActionRecord, StrikeError> {
        self.transition(
            action_id,
            expected_revision,
            ActionState::Completed,
            Some(outcome),
            None,
            now_ms,
        )
    }

    /// Transitions `Dispatching -> Unknown` when side-effect certainty is lost.
    pub fn mark_unknown(
        &mut self,
        action_id: &str,
        expected_revision: u64,
        reason: impl Into<String>,
        now_ms: u64,
    ) -> Result<ActionRecord, StrikeError> {
        self.transition(
            action_id,
            expected_revision,
            ActionState::Unknown,
            None,
            Some(reason.into()),
            now_ms,
        )
    }

    fn transition(
        &mut self,
        action_id: &str,
        expected_revision: u64,
        target: ActionState,
        outcome: Option<JsonValue>,
        reason: Option<String>,
        now_ms: u64,
    ) -> Result<ActionRecord, StrikeError> {
        let mut next =
            self.records
                .get(action_id)
                .cloned()
                .ok_or_else(|| StrikeError::NotFound {
                    entity: "action".into(),
                    id: action_id.to_owned(),
                })?;
        if next.revision != expected_revision {
            return Err(StrikeError::RevisionConflict {
                entity: "action".into(),
                id: action_id.to_owned(),
                expected_revision,
                actual_revision: next.revision,
            });
        }
        if !next.state.can_transition_to(target) {
            return Err(StrikeError::InvalidTransition {
                entity: "action".into(),
                from: next.state.as_str().into(),
                to: target.as_str().into(),
            });
        }
        next.state = target;
        next.revision = next.revision.saturating_add(1);
        if outcome.is_some() {
            next.outcome = outcome;
        }
        if reason.is_some() {
            next.reason = reason;
        }
        next.updated_at_ms = now_ms.max(next.updated_at_ms);
        self.persist(&next)?;
        Ok(next)
    }

    /// Startup crash recovery: converts every leftover `Dispatching` record into `Unknown`
    /// with a durable WAL commit so no interrupted side-effect is ever silently re-dispatched.
    pub fn recover_in_flight(&mut self, now_ms: u64) -> Result<Vec<ActionRecord>, StrikeError> {
        let in_flight_ids: Vec<String> = self
            .records
            .values()
            .filter(|r| r.state == ActionState::Dispatching)
            .map(|r| r.action_id.clone())
            .collect();

        let mut recovered = Vec::with_capacity(in_flight_ids.len());
        for id in in_flight_ids {
            let rev = self.records[&id].revision;
            let rec = self.mark_unknown(&id, rev, "recovered_in_flight_after_crash", now_ms)?;
            recovered.push(rec);
        }
        Ok(recovered)
    }

    /// Writes a checksummed atomic snapshot and truncates the WAL.
    pub fn compact(&mut self) -> Result<(), StrikeError> {
        if let Some(storage) = &mut self.storage {
            let snap = ActionLedgerSnapshot {
                records: self.records.clone(),
            };
            storage.compact(self.wal_seq, &snap)?;
        }
        Ok(())
    }

    pub fn get(&self, action_id: &str) -> Option<&ActionRecord> {
        self.records.get(action_id)
    }

    pub fn list(&self) -> Vec<&ActionRecord> {
        self.records.values().collect()
    }

    pub fn in_flight(&self) -> Vec<&ActionRecord> {
        self.records
            .values()
            .filter(|r| r.state == ActionState::Dispatching)
            .collect()
    }
}

// ============================================================================
// 4. Crash-Safe CAS TaskStore
// ============================================================================

/// Task execution lifecycle status matching the normative orchestrator state machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskStatus {
    Planning,
    Running,
    Pausing,
    Paused,
    AwaitingInput,
    Interrupted,
    Succeeded,
    Failed,
    Stopped,
}

impl TaskStatus {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Planning => "planning",
            Self::Running => "running",
            Self::Pausing => "pausing",
            Self::Paused => "paused",
            Self::AwaitingInput => "awaiting_input",
            Self::Interrupted => "interrupted",
            Self::Succeeded => "succeeded",
            Self::Failed => "failed",
            Self::Stopped => "stopped",
        }
    }

    pub const fn is_active(self) -> bool {
        matches!(self, Self::Planning | Self::Running | Self::Pausing)
    }

    pub const fn is_terminal(self) -> bool {
        matches!(self, Self::Succeeded | Self::Failed | Self::Stopped)
    }

    /// Validates whether `self -> next` is permitted (allowing same-state non-terminal commits).
    pub const fn can_transition_to(self, next: Self) -> bool {
        if self.is_terminal() {
            return false;
        }
        if matches!(
            (self, next),
            (Self::Planning, Self::Planning)
                | (Self::Running, Self::Running)
                | (Self::Pausing, Self::Pausing)
                | (Self::Paused, Self::Paused)
                | (Self::AwaitingInput, Self::AwaitingInput)
                | (Self::Interrupted, Self::Interrupted)
        ) {
            return true;
        }
        matches!(
            (self, next),
            (
                Self::Planning,
                Self::Running
                    | Self::Pausing
                    | Self::Paused
                    | Self::AwaitingInput
                    | Self::Failed
                    | Self::Stopped
                    | Self::Interrupted
            ) | (
                Self::Running,
                Self::Planning
                    | Self::Pausing
                    | Self::Paused
                    | Self::AwaitingInput
                    | Self::Succeeded
                    | Self::Failed
                    | Self::Stopped
                    | Self::Interrupted
            ) | (
                Self::Pausing,
                Self::Paused | Self::AwaitingInput | Self::Stopped | Self::Interrupted
            ) | (
                Self::Paused,
                Self::Planning
                    | Self::Running
                    | Self::Pausing
                    | Self::AwaitingInput
                    | Self::Failed
                    | Self::Stopped
                    | Self::Interrupted
            ) | (
                Self::AwaitingInput,
                Self::Planning
                    | Self::Running
                    | Self::Pausing
                    | Self::Paused
                    | Self::Failed
                    | Self::Stopped
                    | Self::Interrupted
            ) | (
                Self::Interrupted,
                Self::Planning | Self::Running | Self::AwaitingInput | Self::Failed | Self::Stopped
            )
        )
    }
}

/// Durable CAS-versioned task record stored in [`TaskStore`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TaskRecord {
    pub task_id: String,
    pub query: String,
    pub mode: String,
    pub status: TaskStatus,
    #[serde(with = "serde_decimal")]
    pub revision: u64,
    #[serde(with = "serde_decimal")]
    pub used_requests: u64,
    #[serde(with = "serde_decimal")]
    pub plan_revision: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub owner_token: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub final_summary: Option<String>,
    #[serde(with = "serde_decimal")]
    pub created_at_ms: u64,
    #[serde(with = "serde_decimal")]
    pub updated_at_ms: u64,
}

/// Monotonic per-store task audit event.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TaskEvent {
    #[serde(with = "serde_decimal")]
    pub seq: u64,
    pub task_id: String,
    #[serde(with = "serde_decimal")]
    pub revision: u64,
    pub kind: String,
    pub detail: JsonValue,
    #[serde(with = "serde_decimal")]
    pub timestamp_ms: u64,
}

/// Atomic progress update request checked against `expected_revision` CAS.
#[derive(Debug, Clone)]
pub struct TaskProgressUpdate {
    pub task_id: String,
    pub owner_token: String,
    pub expected_revision: u64,
    pub status: TaskStatus,
    pub reason: String,
    pub model_requests_delta: u64,
    pub plan_revision: Option<u64>,
    pub final_summary: Option<String>,
    pub now_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct TaskWalMutation {
    task: TaskRecord,
    event: TaskEvent,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct TaskStoreSnapshot {
    next_event_seq: u64,
    tasks: BTreeMap<String, TaskRecord>,
    events: Vec<TaskEvent>,
}

/// Crash-safe optimistic-CAS task store backed by checksummed JSON WAL + atomic snapshots.
#[derive(Debug)]
pub struct TaskStore {
    tasks: BTreeMap<String, TaskRecord>,
    events: Vec<TaskEvent>,
    next_event_seq: u64,
    wal_seq: u64,
    storage: Option<JsonWalFiles>,
}

impl TaskStore {
    /// Creates an in-memory [`TaskStore`].
    pub fn in_memory() -> Self {
        Self {
            tasks: BTreeMap::new(),
            events: Vec::new(),
            next_event_seq: 1,
            wal_seq: 0,
            storage: None,
        }
    }

    /// Opens or creates a crash-safe JSON WAL [`TaskStore`] in `dir`.
    pub fn open(dir: impl AsRef<Path>) -> Result<Self, StrikeError> {
        let (wal_path, snapshot_path) = JsonWalFiles::open_dir(dir.as_ref(), "task_store")?;
        let (mut wal_seq, mut state) =
            match JsonWalFiles::load_snapshot::<TaskStoreSnapshot>(&snapshot_path)? {
                Some((seq, snap)) => (seq, snap),
                None => (
                    0,
                    TaskStoreSnapshot {
                        next_event_seq: 1,
                        tasks: BTreeMap::new(),
                        events: Vec::new(),
                    },
                ),
            };
        wal_seq = JsonWalFiles::replay_wal::<TaskWalMutation>(&wal_path, wal_seq, |m| {
            state.next_event_seq = state.next_event_seq.max(m.event.seq.saturating_add(1));
            state.tasks.insert(m.task.task_id.clone(), m.task);
            state.events.push(m.event);
        })?;
        let storage = JsonWalFiles::open_append(wal_path, snapshot_path)?;
        Ok(Self {
            tasks: state.tasks,
            events: state.events,
            next_event_seq: state.next_event_seq.max(1),
            wal_seq,
            storage: Some(storage),
        })
    }

    fn commit_mutation(
        &mut self,
        task: TaskRecord,
        kind: impl Into<String>,
        detail: JsonValue,
        now_ms: u64,
    ) -> Result<TaskRecord, StrikeError> {
        let seq = self.next_event_seq;
        let event = TaskEvent {
            seq,
            task_id: task.task_id.clone(),
            revision: task.revision,
            kind: kind.into(),
            detail,
            timestamp_ms: now_ms,
        };
        let next_wal_seq = self.wal_seq.saturating_add(1);
        let mutation = TaskWalMutation {
            task: task.clone(),
            event: event.clone(),
        };
        if let Some(storage) = &mut self.storage {
            storage.append_op(next_wal_seq, &mutation)?;
        }
        self.wal_seq = next_wal_seq;
        self.next_event_seq = seq.saturating_add(1);
        self.tasks.insert(task.task_id.clone(), task.clone());
        self.events.push(event);
        Ok(task)
    }

    /// Creates a new task in `Planning` status at `revision = 0`.
    pub fn create_task(
        &mut self,
        task_id: impl Into<String>,
        query: impl Into<String>,
        mode: impl Into<String>,
        now_ms: u64,
    ) -> Result<TaskRecord, StrikeError> {
        let task_id = task_id.into();
        let query = query.into();
        let mode = mode.into();
        if task_id.trim().is_empty() || query.trim().is_empty() {
            return Err(StrikeError::InvalidRequest {
                reason: "task_id and query must be non-empty".into(),
            });
        }
        if mode != "sequential" && mode != "parallel" {
            return Err(StrikeError::ValidationFailed {
                field: "mode".into(),
                reason: "mode must be 'sequential' or 'parallel'".into(),
            });
        }
        if self.tasks.contains_key(&task_id) {
            return Err(StrikeError::AlreadyExists {
                entity: "task".into(),
                id: task_id,
            });
        }
        let rec = TaskRecord {
            task_id,
            query,
            mode: mode.clone(),
            status: TaskStatus::Planning,
            revision: 0,
            used_requests: 0,
            plan_revision: 0,
            owner_token: None,
            final_summary: None,
            created_at_ms: now_ms,
            updated_at_ms: now_ms,
        };
        self.commit_mutation(
            rec,
            "created",
            JsonValue::object([("mode", JsonValue::String(mode))]),
            now_ms,
        )
    }

    /// Claims exclusive runner ownership on a non-terminal task using `expected_revision` CAS.
    pub fn claim_runner(
        &mut self,
        task_id: &str,
        expected_revision: u64,
        owner_token: impl Into<String>,
        now_ms: u64,
    ) -> Result<TaskRecord, StrikeError> {
        let owner_token = owner_token.into();
        if owner_token.trim().is_empty() {
            return Err(StrikeError::InvalidRequest {
                reason: "owner_token must be non-empty".into(),
            });
        }
        let mut next = self
            .tasks
            .get(task_id)
            .cloned()
            .ok_or_else(|| StrikeError::NotFound {
                entity: "task".into(),
                id: task_id.to_owned(),
            })?;
        if next.status.is_terminal() {
            return Err(StrikeError::InvalidTransition {
                entity: "task".into(),
                from: next.status.as_str().into(),
                to: "claimed".into(),
            });
        }
        if next.revision != expected_revision {
            return Err(StrikeError::RevisionConflict {
                entity: "task".into(),
                id: task_id.to_owned(),
                expected_revision,
                actual_revision: next.revision,
            });
        }
        if let Some(holder) = &next.owner_token
            && holder != &owner_token
        {
            return Err(StrikeError::ResourceBusy {
                resource: format!("task:{task_id}"),
                holder: Some(holder.clone()),
            });
        }
        next.owner_token = Some(owner_token.clone());
        next.revision = next.revision.saturating_add(1);
        next.updated_at_ms = now_ms.max(next.updated_at_ms);
        self.commit_mutation(
            next,
            "runner_claimed",
            JsonValue::object([("owner_token", JsonValue::String(owner_token))]),
            now_ms,
        )
    }

    /// Atomically saves task progress, validating owner token, `expected_revision` CAS,
    /// and the [`TaskStatus`] transition matrix.
    pub fn save_progress(&mut self, update: TaskProgressUpdate) -> Result<TaskRecord, StrikeError> {
        if update.reason.trim().is_empty() {
            return Err(StrikeError::InvalidRequest {
                reason: "progress reason must be non-empty".into(),
            });
        }
        if update.status == TaskStatus::Succeeded && update.final_summary.is_none() {
            return Err(StrikeError::ValidationFailed {
                field: "final_summary".into(),
                reason: "succeeded task requires final_summary".into(),
            });
        }
        let mut next =
            self.tasks
                .get(&update.task_id)
                .cloned()
                .ok_or_else(|| StrikeError::NotFound {
                    entity: "task".into(),
                    id: update.task_id.clone(),
                })?;
        if next.owner_token.as_deref() != Some(update.owner_token.as_str()) {
            return Err(StrikeError::PolicyRefused {
                category: "task_runner".into(),
                reason: "caller does not hold active runner ownership".into(),
            });
        }
        if next.revision != update.expected_revision {
            return Err(StrikeError::RevisionConflict {
                entity: "task".into(),
                id: update.task_id,
                expected_revision: update.expected_revision,
                actual_revision: next.revision,
            });
        }
        if !next.status.can_transition_to(update.status) {
            return Err(StrikeError::InvalidTransition {
                entity: "task".into(),
                from: next.status.as_str().into(),
                to: update.status.as_str().into(),
            });
        }

        next.status = update.status;
        next.revision = next.revision.saturating_add(1);
        next.used_requests = next
            .used_requests
            .saturating_add(update.model_requests_delta);
        if let Some(plan_rev) = update.plan_revision {
            next.plan_revision = plan_rev;
        }
        if let Some(summary) = update.final_summary {
            next.final_summary = Some(summary);
        }
        if next.status.is_terminal() {
            next.owner_token = None;
        }
        next.updated_at_ms = update.now_ms.max(next.updated_at_ms);

        let detail = JsonValue::object([
            ("status", JsonValue::String(next.status.as_str().into())),
            ("reason", JsonValue::String(update.reason)),
        ]);
        self.commit_mutation(next, "progress", detail, update.now_ms)
    }

    /// Releases runner ownership; if the task is still active, marks it `Interrupted`.
    pub fn release_runner(
        &mut self,
        task_id: &str,
        owner_token: &str,
        now_ms: u64,
    ) -> Result<TaskRecord, StrikeError> {
        let mut next = self
            .tasks
            .get(task_id)
            .cloned()
            .ok_or_else(|| StrikeError::NotFound {
                entity: "task".into(),
                id: task_id.to_owned(),
            })?;
        if next.owner_token.as_deref() != Some(owner_token) {
            return Err(StrikeError::PolicyRefused {
                category: "task_runner".into(),
                reason: "cannot release runner owned by another token".into(),
            });
        }
        let interrupted = next.status.is_active();
        if interrupted {
            next.status = TaskStatus::Interrupted;
        }
        next.owner_token = None;
        next.revision = next.revision.saturating_add(1);
        next.updated_at_ms = now_ms.max(next.updated_at_ms);
        let kind = if interrupted {
            "interrupted"
        } else {
            "runner_released"
        };
        let detail = JsonValue::object([("reason", JsonValue::String("runner_released".into()))]);
        self.commit_mutation(next, kind, detail, now_ms)
    }

    /// Startup crash recovery: interrupts all active or still-owned tasks left behind
    /// by a crashed runner and clears their `owner_token`.
    pub fn recover_in_flight(&mut self, now_ms: u64) -> Result<Vec<TaskRecord>, StrikeError> {
        let ids: Vec<String> = self
            .tasks
            .values()
            .filter(|t| t.status.is_active() || t.owner_token.is_some())
            .map(|t| t.task_id.clone())
            .collect();
        let mut recovered = Vec::with_capacity(ids.len());
        for id in ids {
            let mut next = self.tasks[&id].clone();
            if next.status.is_active() {
                next.status = TaskStatus::Interrupted;
            }
            next.owner_token = None;
            next.revision = next.revision.saturating_add(1);
            next.updated_at_ms = now_ms.max(next.updated_at_ms);
            let committed = self.commit_mutation(
                next,
                "interrupted",
                JsonValue::object([
                    ("reason", JsonValue::String("runner_lost".into())),
                    ("unfinished_outcomes", JsonValue::String("unknown".into())),
                ]),
                now_ms,
            )?;
            recovered.push(committed);
        }
        Ok(recovered)
    }

    /// Writes a checksummed atomic snapshot and truncates the WAL.
    pub fn compact(&mut self) -> Result<(), StrikeError> {
        if let Some(storage) = &mut self.storage {
            let snap = TaskStoreSnapshot {
                next_event_seq: self.next_event_seq,
                tasks: self.tasks.clone(),
                events: self.events.clone(),
            };
            storage.compact(self.wal_seq, &snap)?;
        }
        Ok(())
    }

    /// Commit an operator edit with the same CAS and durable event boundary as runner progress.
    pub fn edit_draft(
        &mut self,
        task_id: &str,
        expected_revision: u64,
        query: Option<String>,
        status: TaskStatus,
        reason: &str,
        now_ms: u64,
    ) -> Result<TaskRecord, StrikeError> {
        let mut record = self
            .tasks
            .get(task_id)
            .cloned()
            .ok_or_else(|| StrikeError::NotFound {
                entity: "task".into(),
                id: task_id.into(),
            })?;
        if record.owner_token.is_some()
            || record.revision != expected_revision
            || !record.status.can_transition_to(status)
            || !matches!(
                status,
                TaskStatus::AwaitingInput | TaskStatus::Paused | TaskStatus::Stopped
            )
        {
            return Err(StrikeError::InvalidRequest {
                reason: "Draft is owned, stale or closed".into(),
            });
        }
        if let Some(q) = query {
            if q.trim().is_empty()
                || q.len() > 4096
                || crate::memory_store::contains_sensitive_memory(&q)
            {
                return Err(StrikeError::InvalidRequest {
                    reason: "Draft text rejected".into(),
                });
            }
            record.query = q;
            record.plan_revision = record.plan_revision.saturating_add(1);
        }
        record.updated_at_ms = now_ms.max(record.updated_at_ms);
        record.revision = record.revision.saturating_add(1);
        record.status = status;
        self.commit_mutation(record, "draft", JsonValue::String(reason.into()), now_ms)
    }

    /// Erase a closed task and its events together at a durable snapshot boundary.
    pub fn destroy_closed(&mut self, id: &str) -> Result<(), StrikeError> {
        if self
            .tasks
            .get(id)
            .is_none_or(|t| !t.status.is_terminal() || t.owner_token.is_some())
        {
            return Err(StrikeError::InvalidRequest {
                reason: "Stop the task first".into(),
            });
        }
        self.tasks.remove(id);
        self.events.retain(|event| event.task_id != id);
        self.compact()
    }

    pub fn get_task(&self, task_id: &str) -> Option<&TaskRecord> {
        self.tasks.get(task_id)
    }

    pub fn list_tasks(&self) -> Vec<&TaskRecord> {
        self.tasks.values().collect()
    }

    pub fn events_after(&self, task_id: &str, after_seq: u64) -> Vec<&TaskEvent> {
        self.events
            .iter()
            .filter(|e| e.task_id == task_id && e.seq > after_seq)
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::authority::StrikeErrorCode;
    use std::thread;

    fn temp_test_dir(tag: &str) -> PathBuf {
        let seq = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "skystrike_ledger_{tag}_{}_{seq}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn sha256_matches_nist_fips_180_4_vectors_and_canonical_json_sorts_keys() {
        assert_eq!(
            json_codec::sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            json_codec::sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            json_codec::sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );

        // Two JSON objects with identical members in different input orders produce identical hashes.
        let a = json_codec::parse_json_str(r#"{"b":2,"a":[1,true,"hi\n\u2603"]}"#).unwrap();
        let b = json_codec::parse_json_str(r#"{"a":[1,true,"hi\n☃"],"b":2}"#).unwrap();
        assert_eq!(
            canonical_request_hash(&a).unwrap(),
            canonical_request_hash(&b).unwrap()
        );

        // Surrogate pair decoding produces exact scalar (U+1F680 rocket).
        let emoji = json_codec::parse_json_str(r#""\uD83D\uDE80""#).unwrap();
        assert_eq!(emoji, JsonValue::String("🚀".into()));

        // Duplicate keys are rejected strictly.
        assert!(json_codec::parse_json_str(r#"{"x":1,"x":2}"#).is_err());
    }

    #[test]
    fn idempotency_ledger_lifecycle_join_replay_conflict_and_owner_lost() {
        let ledger: IdempotencyLedger<String> = IdempotencyLedger::new(IdempotencyConfig {
            ttl: Duration::from_secs(60),
            ..Default::default()
        });
        let t0 = Instant::now();
        let req = JsonValue::object([
            ("tool", JsonValue::String("click".into())),
            ("x", JsonValue::UInt(120)),
        ]);

        // 1. First caller reserves -> New.
        let res_id = match ledger.reserve_canonical("mcp", "k1", &req, t0).unwrap() {
            IdempotencyOutcome::New { reservation_id } => reservation_id,
            other => panic!("expected New, got {other:?}"),
        };
        ledger.mark_running(&res_id, "tx-1").unwrap();
        // Idempotent mark_running with same tx_id succeeds; different tx_id fails.
        ledger.mark_running(&res_id, "tx-1").unwrap();
        assert_eq!(
            ledger.mark_running(&res_id, "tx-2").unwrap_err().code(),
            StrikeErrorCode::InvalidTransition
        );

        // 2. Conflicting payload on same key -> Conflict.
        let different_req = JsonValue::object([
            ("tool", JsonValue::String("click".into())),
            ("x", JsonValue::UInt(999)),
        ]);
        assert!(matches!(
            ledger
                .reserve_canonical("mcp", "k1", &different_req, t0)
                .unwrap(),
            IdempotencyOutcome::Conflict { .. }
        ));

        // 3. Matching duplicate caller -> Join and receives result when owner completes.
        let join_res_id = match ledger.reserve_canonical("mcp", "k1", &req, t0).unwrap() {
            IdempotencyOutcome::Join {
                reservation_id,
                transaction_id,
            } => {
                assert_eq!(transaction_id.as_deref(), Some("tx-1"));
                reservation_id
            }
            other => panic!("expected Join, got {other:?}"),
        };
        let ledger_bg = ledger.clone();
        let join_handle = thread::spawn(move || {
            ledger_bg
                .join(&join_res_id, Duration::from_secs(2))
                .unwrap()
        });
        thread::sleep(Duration::from_millis(15));
        ledger
            .complete(
                &res_id,
                "ok-result".into(),
                9,
                t0 + Duration::from_millis(15),
            )
            .unwrap();
        assert_eq!(
            join_handle.join().unwrap(),
            IdempotencyJoinResult::Completed("ok-result".into())
        );

        // 4. Subsequent identical reserve -> Replay.
        assert_eq!(
            ledger
                .reserve_canonical("mcp", "k1", &req, t0 + Duration::from_secs(1))
                .unwrap(),
            IdempotencyOutcome::Replay {
                response: "ok-result".into()
            }
        );

        // 5. Unfinished reservation that expires becomes OwnerLost tombstone (never re-runs!).
        let _res2 = match ledger.reserve_canonical("mcp", "k2", &req, t0).unwrap() {
            IdempotencyOutcome::New { reservation_id } => reservation_id,
            other => panic!("expected New, got {other:?}"),
        };
        let t_later = t0 + Duration::from_secs(61);
        assert!(matches!(
            ledger
                .reserve_canonical("mcp", "k2", &req, t_later)
                .unwrap(),
            IdempotencyOutcome::OwnerLost { .. }
        ));
    }

    #[test]
    fn request_ledger_enforces_128_limit_1mib_image_first_eviction_and_watermark() {
        let mut ledger: RequestLedger<u64, String, String> = RequestLedger::new();

        // Fill with 4 records that carry heavy image attachments totalling > 1 MiB.
        for id in 1..=4u64 {
            assert_eq!(
                ledger.reserve(id, format!("act-{id}"), 64).unwrap(),
                RequestReserveOutcome::Reserved
            );
            assert!(
                ledger
                    .settle(&id, format!("done-{id}"), 64, Some(vec![0xAB; 300 * 1024]))
                    .unwrap()
            );
        }
        // All 4 receipt records MUST survive because image attachments are evicted first!
        assert_eq!(ledger.len(), 4);
        assert!(ledger.total_bytes() <= REQUEST_LEDGER_MAX_BYTES);
        assert!(
            ledger.get(&1).unwrap().1.is_none(),
            "oldest attachment must be evicted first"
        );
        assert!(
            ledger.get(&4).unwrap().1.is_some(),
            "newest attachment should still fit"
        );

        // Enforce 128-record ceiling.
        for id in 5..=140u64 {
            assert_eq!(
                ledger.reserve(id, format!("act-{id}"), 64).unwrap(),
                RequestReserveOutcome::Reserved
            );
        }
        assert_eq!(ledger.len(), REQUEST_LEDGER_MAX_RECORDS);
        assert!(ledger.get(&1).is_none());

        // Evicted key below watermark is permanently Retired, and late settle does not resurrect it.
        assert_eq!(
            ledger.reserve(1, "act-1".into(), 64).unwrap(),
            RequestReserveOutcome::Retired
        );
        assert!(!ledger.settle(&1, "late".into(), 64, None).unwrap());

        // Privacy revocation drops attachments and pending records while preserving watermark.
        ledger.revoke_privacy();
        assert_eq!(ledger.attachment_bytes(), 0);
        assert_eq!(ledger.watermark(), Some(&140));
        assert_eq!(
            ledger.reserve(140, "act-140".into(), 64).unwrap(),
            RequestReserveOutcome::Retired
        );
    }

    #[test]
    fn action_ledger_cas_wal_persistence_torn_tail_and_recover_in_flight() {
        let dir = temp_test_dir("actions");
        let args_hash =
            canonical_request_hash(&JsonValue::object([("k", JsonValue::UInt(1))])).unwrap();

        {
            let mut ledger = ActionLedger::open(&dir).unwrap();
            let a1 = ledger
                .create(
                    "act-1",
                    "task-1",
                    Some("s1".into()),
                    "click",
                    &args_hash,
                    ExecutionEpoch(1),
                    100,
                )
                .unwrap();
            assert_eq!(a1.revision, 1);
            assert_eq!(a1.state, ActionState::Pending);

            // Wrong CAS revision fails with RevisionConflict.
            assert_eq!(
                ledger.authorize("act-1", 99, 101).unwrap_err().code(),
                StrikeErrorCode::RevisionConflict
            );
            let a1 = ledger.authorize("act-1", 1, 102).unwrap();
            assert_eq!(a1.revision, 2);

            // Tampered args hash rejected before dispatch.
            assert_eq!(
                ledger
                    .begin_dispatch("act-1", 2, "deadbeef", 103)
                    .unwrap_err()
                    .code(),
                StrikeErrorCode::IdempotencyConflict
            );
            let a1 = ledger.begin_dispatch("act-1", 2, &args_hash, 104).unwrap();
            assert_eq!(a1.state, ActionState::Dispatching);
            assert_eq!(a1.revision, 3);

            // Create and complete a second action.
            let a2 = ledger
                .create(
                    "act-2",
                    "task-1",
                    None,
                    "type",
                    &args_hash,
                    ExecutionEpoch(1),
                    105,
                )
                .unwrap();
            let a2 = ledger.authorize(&a2.action_id, a2.revision, 106).unwrap();
            let a2 = ledger
                .begin_dispatch(&a2.action_id, a2.revision, &args_hash, 107)
                .unwrap();
            let a2 = ledger
                .complete(&a2.action_id, a2.revision, JsonValue::Bool(true), 108)
                .unwrap();
            assert_eq!(a2.state, ActionState::Completed);

            // Simulate a crash mid-write leaving a torn partial line in the WAL.
            let wal_path = dir.join("action_ledger.wal.jsonl");
            let mut f = OpenOptions::new().append(true).open(&wal_path).unwrap();
            f.write_all(br#"{"seq":999,"checksum":"broken"#).unwrap();
            f.sync_all().unwrap();
        }

        // Reopen after crash: torn tail is safely discarded, act-1 is still Dispatching.
        let mut reopened = ActionLedger::open(&dir).unwrap();
        assert_eq!(
            reopened.get("act-1").unwrap().state,
            ActionState::Dispatching
        );
        assert_eq!(reopened.get("act-2").unwrap().state, ActionState::Completed);

        // Startup recover_in_flight converts Dispatching -> Unknown durably!
        let recovered = reopened.recover_in_flight(200).unwrap();
        assert_eq!(recovered.len(), 1);
        assert_eq!(recovered[0].action_id, "act-1");
        assert_eq!(recovered[0].state, ActionState::Unknown);
        assert_eq!(recovered[0].revision, 4);

        // Compact and reopen again to verify atomic snapshot round-trip.
        reopened.compact().unwrap();
        drop(reopened);
        let after_compact = ActionLedger::open(&dir).unwrap();
        assert_eq!(
            after_compact.get("act-1").unwrap().state,
            ActionState::Unknown
        );
        assert_eq!(
            after_compact.get("act-2").unwrap().state,
            ActionState::Completed
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn task_store_cas_transitions_events_and_crash_recovery() {
        let dir = temp_test_dir("tasks");
        {
            let mut store = TaskStore::open(&dir).unwrap();
            let t = store
                .create_task("t-1", "open settings", "sequential", 1000)
                .unwrap();
            assert_eq!(t.revision, 0);
            assert_eq!(t.status, TaskStatus::Planning);

            let t = store.claim_runner("t-1", 0, "runner-a", 1010).unwrap();
            assert_eq!(t.revision, 1);

            // Second runner cannot steal ownership.
            assert_eq!(
                store
                    .claim_runner("t-1", 1, "runner-b", 1011)
                    .unwrap_err()
                    .code(),
                StrikeErrorCode::ResourceBusy
            );

            // CAS mismatch fails.
            assert_eq!(
                store
                    .save_progress(TaskProgressUpdate {
                        task_id: "t-1".into(),
                        owner_token: "runner-a".into(),
                        expected_revision: 0,
                        status: TaskStatus::Running,
                        reason: "start".into(),
                        model_requests_delta: 1,
                        plan_revision: Some(1),
                        final_summary: None,
                        now_ms: 1020,
                    })
                    .unwrap_err()
                    .code(),
                StrikeErrorCode::RevisionConflict
            );

            let t = store
                .save_progress(TaskProgressUpdate {
                    task_id: "t-1".into(),
                    owner_token: "runner-a".into(),
                    expected_revision: 1,
                    status: TaskStatus::Running,
                    reason: "executing step 1".into(),
                    model_requests_delta: 2,
                    plan_revision: Some(1),
                    final_summary: None,
                    now_ms: 1025,
                })
                .unwrap();
            assert_eq!(t.revision, 2);
            assert_eq!(t.used_requests, 2);

            // Succeeded without final_summary is rejected.
            assert_eq!(
                store
                    .save_progress(TaskProgressUpdate {
                        task_id: "t-1".into(),
                        owner_token: "runner-a".into(),
                        expected_revision: 2,
                        status: TaskStatus::Succeeded,
                        reason: "done".into(),
                        model_requests_delta: 0,
                        plan_revision: None,
                        final_summary: None,
                        now_ms: 1030,
                    })
                    .unwrap_err()
                    .code(),
                StrikeErrorCode::ValidationFailed
            );
        }

        // Simulate crash recovery after reopen while task was still Running & owned.
        let mut recovered_store = TaskStore::open(&dir).unwrap();
        let interrupted = recovered_store.recover_in_flight(2000).unwrap();
        assert_eq!(interrupted.len(), 1);
        assert_eq!(interrupted[0].status, TaskStatus::Interrupted);
        assert_eq!(interrupted[0].owner_token, None);
        assert_eq!(interrupted[0].revision, 3);

        // Events cursor is strictly monotonic and replayable.
        let events = recovered_store.events_after("t-1", 0);
        assert_eq!(events.len(), 4);
        assert!(events.windows(2).all(|w| w[1].seq == w[0].seq + 1));

        // Compact + reload preserves exact state and event history.
        recovered_store.compact().unwrap();
        drop(recovered_store);
        let final_store = TaskStore::open(&dir).unwrap();
        assert_eq!(
            final_store.get_task("t-1").unwrap().status,
            TaskStatus::Interrupted
        );
        assert_eq!(final_store.events_after("t-1", 2).len(), 2);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn idempotency_shutdown_and_budget_enforcement() {
        let ledger: IdempotencyLedger<String> = IdempotencyLedger::new(IdempotencyConfig {
            max_result_bytes: 16,
            ..Default::default()
        });
        let t0 = Instant::now();
        let res_id = match ledger.reserve("cli", "k-big", "hash-a", t0).unwrap() {
            IdempotencyOutcome::New { reservation_id } => reservation_id,
            other => panic!("expected New, got {other:?}"),
        };
        assert_eq!(
            ledger
                .complete(&res_id, "too-large".into(), 64, t0)
                .unwrap_err()
                .code(),
            StrikeErrorCode::BudgetExceeded
        );

        let bg = ledger.clone();
        let rid = res_id.clone();
        let waiter = thread::spawn(move || bg.join(&rid, Duration::from_secs(2)).unwrap());
        thread::sleep(Duration::from_millis(15));
        assert_eq!(ledger.shutdown("daemon_stop", t0), 1);
        assert!(matches!(
            waiter.join().unwrap(),
            IdempotencyJoinResult::OwnerLost { .. }
        ));
        assert_eq!(
            ledger
                .reserve("cli", "k-new", "hash-b", t0)
                .unwrap_err()
                .code(),
            StrikeErrorCode::ServiceUnavailable
        );
        assert!(ledger.diagnostics().closed);
    }

    #[test]
    fn action_ledger_detects_mid_file_wal_tampering_and_invalid_transitions() {
        let dir = temp_test_dir("actions_tamper");
        let args_hash = "abc123";
        {
            let mut ledger = ActionLedger::open(&dir).unwrap();
            let a = ledger
                .create("a1", "t1", None, "click", args_hash, ExecutionEpoch(1), 10)
                .unwrap();
            // Cannot jump Pending -> Completed directly.
            assert_eq!(
                ledger
                    .complete(&a.action_id, a.revision, JsonValue::Null, 11)
                    .unwrap_err()
                    .code(),
                StrikeErrorCode::InvalidTransition
            );
            let a = ledger.deny(&a.action_id, a.revision, "policy", 12).unwrap();
            // Denied is terminal.
            assert_eq!(
                ledger
                    .authorize(&a.action_id, a.revision, 13)
                    .unwrap_err()
                    .code(),
                StrikeErrorCode::InvalidTransition
            );
        }
        // Corrupt a committed newline-terminated WAL line -> must fail closed with StorageCorrupt.
        let wal_path = dir.join("action_ledger.wal.jsonl");
        let raw = fs::read_to_string(&wal_path).unwrap();
        let tampered = raw.replace("click", "clack");
        fs::write(&wal_path, tampered).unwrap();
        assert_eq!(
            ActionLedger::open(&dir).unwrap_err().code(),
            StrikeErrorCode::StorageCorrupt
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn task_store_release_runner_interrupts_active_but_preserves_paused() {
        let mut store = TaskStore::in_memory();
        store.create_task("t-pause", "work", "parallel", 1).unwrap();
        let t = store.claim_runner("t-pause", 0, "r1", 2).unwrap();
        let t = store
            .save_progress(TaskProgressUpdate {
                task_id: "t-pause".into(),
                owner_token: "r1".into(),
                expected_revision: t.revision,
                status: TaskStatus::Paused,
                reason: "user paused".into(),
                model_requests_delta: 0,
                plan_revision: None,
                final_summary: None,
                now_ms: 3,
            })
            .unwrap();
        assert_eq!(t.status, TaskStatus::Paused);
        let released = store.release_runner("t-pause", "r1", 4).unwrap();
        assert_eq!(released.status, TaskStatus::Paused);
        assert_eq!(released.owner_token, None);

        // Active task released unexpectedly transitions to Interrupted.
        let t = store
            .claim_runner("t-pause", released.revision, "r2", 5)
            .unwrap();
        let t = store
            .save_progress(TaskProgressUpdate {
                task_id: "t-pause".into(),
                owner_token: "r2".into(),
                expected_revision: t.revision,
                status: TaskStatus::Running,
                reason: "resumed".into(),
                model_requests_delta: 1,
                plan_revision: None,
                final_summary: None,
                now_ms: 6,
            })
            .unwrap();
        assert_eq!(t.status, TaskStatus::Running);
        let aborted = store.release_runner("t-pause", "r2", 7).unwrap();
        assert_eq!(aborted.status, TaskStatus::Interrupted);
    }
}
