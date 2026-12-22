//! The phonemizer must agree with the Swift implementation it was ported from.
//! `fixtures/english.json` was produced by running `KokoroEnglish.swift`.

use epichord::text::english::English;
use epichord::text::phonemizer;
use serde::Deserialize;

#[derive(Deserialize)]
struct Golden {
    text: String,
    region: String,
    phonemes: Option<Vec<String>>,
    phrases: Option<Vec<Phrase>>,
    error: Option<String>,
}

#[derive(Deserialize)]
struct Phrase {
    ids: Vec<i32>,
    length: usize,
}

#[test]
fn matches_the_swift_phonemizer() {
    let goldens: Vec<Golden> = serde_json::from_str(include_str!("fixtures/english.json")).unwrap();
    let us = English::american().unwrap();
    let gb = English::british().unwrap();
    assert!(goldens.len() > 60);
    for golden in goldens {
        let english = if golden.region == "gb" { &gb } else { &us };
        let context = format!("{} {:?}", golden.region, golden.text);
        match (english.encode(&golden.text), &golden.error) {
            (Ok(phrases), None) => {
                let expected = golden.phrases.unwrap();
                assert_eq!(phrases.len(), expected.len(), "{context}");
                for (got, want) in phrases.iter().zip(&expected) {
                    assert_eq!((&got.ids, got.length), (&want.ids, want.length), "{context}");
                }
                let phonemes = golden.phonemes.unwrap();
                assert_eq!(english.phonemes(&golden.text).unwrap(), phonemes, "{context}");
                // The trait object speaks the same way.
                let language = if golden.region == "gb" { "en-GB" } else { "en-US" };
                assert_eq!(phonemizer(language).unwrap().phonemize(&golden.text).unwrap(), phonemes, "{context}");
            }
            (Err(error), Some(message)) => assert_eq!(&error.to_string(), message, "{context}"),
            (got, want) => panic!("{context}: got {:?}, expected error {want:?}", got.map(|p| p.len())),
        }
    }
}
