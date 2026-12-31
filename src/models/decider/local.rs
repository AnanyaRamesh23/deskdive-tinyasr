use crate::frame::FrameSignature;

use futures::future::ready;

use super::*;

/// Inert route for existing four-role configurations.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoopDecider;

impl Decider for NoopDecider {
    fn addressability(&self, _: Ctx, _: String) -> Decision<AddressabilityVerdict> {
        Box::pin(ready(Ok(AddressabilityVerdict::Uncertain)))
    }

    fn verify_frames(&self, _: Ctx, _: VerifyFramesInput) -> Decision<Verdict> {
        Box::pin(ready(Ok(Verdict::Uncertain {
            reason: "Decider disabled".into(),
        })))
    }

    fn rerank_candidates(&self, _: Ctx, _: RerankInput) -> Decision<RerankVerdict> {
        Box::pin(ready(Ok(RerankVerdict::Uncertain)))
    }
}

#[derive(Clone, Default, Debug)]
pub struct LocalDecider {
    pub wake_words: Vec<String>,
}

fn is_combining_mark(c: char) -> bool {
    matches!(
        c,
        '\u{0300}'..='\u{036F}' // Combining diacritical marks
            | '\u{0900}'..='\u{0903}' // Devanagari signs
            | '\u{093A}'..='\u{094F}' // Devanagari vowel signs & virama
            | '\u{0951}'..='\u{0957}'
            | '\u{0962}'..='\u{0963}'
            | '\u{0C81}'..='\u{0C83}' // Kannada signs
            | '\u{0CBC}'
            | '\u{0CBE}'..='\u{0CCD}' // Kannada vowel signs & virama (U+0CCD)
            | '\u{0CD5}'..='\u{0CD6}'
            | '\u{0CE2}'..='\u{0CE3}'
            | '\u{200C}'..='\u{200D}' // ZWNJ / ZWJ inside Indic ligatures
    )
}

fn normalized(text: &str) -> String {
    text.split(|c: char| !c.is_alphanumeric() && !is_combining_mark(c))
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

impl LocalDecider {
    fn classify(&self, transcript: &str, lines: &[String]) -> AddressabilityVerdict {
        use AddressabilityVerdict::*;
        let command = if self.wake_words.is_empty() {
            transcript
        } else {
            let Some((_, rest)) = Self::strip_wake_word(transcript, &self.wake_words) else {
                return Ignore;
            };
            rest
        };
        let text = normalized(command);
        let mut phrase = text.as_str();
        for prefix in [
            "could you ",
            "can you ",
            "please ",
            "请",
            "帮我",
            "можешь ",
            "пожалуйста ",
            "कृपया ",
            "ज़रा ",
            "जरा ",
            "ದಯವಿಟ್ಟು ",
        ] {
            phrase = phrase.strip_prefix(prefix).unwrap_or(phrase).trim_start();
        }
        if chatter(phrase) {
            return Ignore;
        }
        if instruction(phrase)
            || (phrase == "again"
                && lines
                    .last()
                    .is_some_and(|line| instruction(&normalized(line))))
        {
            return Command;
        }
        Uncertain
    }
}

fn chatter(phrase: &str) -> bool {
    matches!(
        phrase,
        "" | "uh"
            | "um"
            | "hmm"
            | "ok"
            | "okay"
            | "thanks"
            | "thank you"
            | "hello"
            | "yeah"
            | "嗯"
            | "好的"
            | "谢谢"
            | "привет"
            | "спасибо"
            | "хорошо"
            | "ладно"
            | "угу"
            | "नमस्ते"
            | "धन्यवाद"
            | "शुक्रिया"
            | "ठीक है"
            | "हाँ"
            | "हां"
            | "अच्छा"
            | "ನಮಸ್ಕಾರ"
            | "ಧನ್ಯವಾದ"
            | "ಧನ್ಯವಾದಗಳು"
            | "ಸರಿ"
            | "ಹೌದು"
            | "ಹೂಂ"
    ) || [
        "i ",
        "we ",
        "he ",
        "she ",
        "they ",
        "did you ",
        "background ",
        "hey guys",
        "how are you",
        "good morning",
        "nice weather",
        "the weather ",
        "我在",
        "他说",
        "她说",
        "मैं ",
        "हम ",
        "वह ",
        "ನಾನು ",
        "ನಾವು ",
        "ಅವರು ",
    ]
    .iter()
    .any(|prefix| phrase.starts_with(prefix))
}

fn instruction(phrase: &str) -> bool {
    let svo_verbs = [
        "click",
        "open",
        "close",
        "launch",
        "scroll",
        "type",
        "press",
        "paste",
        "copy",
        "select",
        "switch",
        "drag",
        "move",
        "save",
        "delete",
        "stop",
        "cancel",
        "minimize",
        "maximize",
        "focus",
        "нажми",
        "кликни",
        "открой",
        "закрой",
        "введи",
        "напечатай",
        "прокрути",
        "переключи",
        "сохрани",
        "удали",
        "стоп",
        "отмени",
        "скопируй",
        "вставь",
        "перетащи",
    ];
    let sov_verbs = [
        // Hindi (Devanagari) verbs (SVO or SOV order)
        "खोलो",
        "खोलें",
        "खोलिए",
        "चलाओ",
        "चलाएं",
        "लिखो",
        "लिखें",
        "दबाओ",
        "दबाएं",
        "चुनो",
        "चुनें",
        "सहेजो",
        "सहेजें",
        "हटाओ",
        "मिटाओ",
        "रोको",
        "रुको",
        "रुकिए",
        // Kannada verbs (SVO or SOV order)
        "ತೆರೆಯಿರಿ",
        "ತೆರೆ",
        "ಮುಚ್ಚಿ",
        "ಮುಚ್ಚು",
        "ಒತ್ತಿ",
        "ಒತ್ತು",
        "ಬರೆಯಿರಿ",
        "ಬರೆ",
        "ಆಯ್ಕೆಮಾಡಿ",
        "ಉಳಿಸಿ",
        "ಅಳಿಸಿ",
        "ನಿಲ್ಲಿಸಿ",
        "ನಿಲ್ಲು",
        "ರದ್ದುಮಾಡಿ",
    ];
    let mut words = phrase.split_whitespace();
    let first = words.next();
    let last = words.last().or(first);
    first.is_some_and(|verb| svo_verbs.contains(&verb) || sov_verbs.contains(&verb))
        || last.is_some_and(|verb| sov_verbs.contains(&verb))
        || [
            "double click ",
            "right click ",
            "点击",
            "打开",
            "关闭",
            "输入",
            "按下",
            "滚动",
            "切换",
            "保存",
            "删除",
            "停止",
            "复制",
            "粘贴",
        ]
        .iter()
        .any(|v| phrase.starts_with(v))
        || [
            "क्लिक करो",
            "क्लिक करें",
            "बंद करो",
            "बंद करें",
            "टाइप करो",
            "टाइप करें",
            "स्क्रॉल करो",
            "स्क्रॉल करें",
            "कॉपी करो",
            "पेस्ट करो",
            "रद्द करो",
            "रद्द करें",
            "ಕ್ಲಿಕ್ ಮಾಡಿ",
            "ಟೈಪ್ ಮಾಡಿ",
            "ಸ್ಕ್ರಾಲ್ ಮಾಡಿ",
            "ಕಾಪಿ ಮಾಡಿ",
            "ಪೇಸ್ಟ್ ಮಾಡಿ",
            "ಬದಲಿಸಿ",
        ]
        .iter()
        .any(|v| phrase.starts_with(v) || phrase.ends_with(v))
}

impl Decider for LocalDecider {
    fn addressability(&self, ctx: Ctx, transcript: String) -> Decision<AddressabilityVerdict> {
        self.addressability_with_context(ctx, transcript, Vec::new())
    }
    fn addressability_with_context(
        &self,
        ctx: Ctx,
        transcript: String,
        lines: Vec<String>,
    ) -> Decision<AddressabilityVerdict> {
        let local = self.clone();
        Box::pin(async move {
            cancellable(&ctx, async {
                Ok(local.classify(&transcript, &recent(lines)))
            })
            .await
        })
    }
    fn assess_condition(&self, _: Ctx, _: ConditionInput) -> Decision<ConditionVerdict> {
        Box::pin(ready(Ok(ConditionVerdict::Uncertain {
            reason: "Local frame comparison cannot evaluate a visual condition".into(),
        })))
    }
    fn verify_frames(&self, ctx: Ctx, input: VerifyFramesInput) -> Decision<Verdict> {
        Box::pin(async move {
            cancellable(&ctx, async {
                tokio::task::spawn_blocking(move || compare(&input.before, &input.after))
                    .await
                    .map_err(|_| ModelError::Unavailable("Frame comparison stopped".into()))
            })
            .await
        })
    }
    fn rerank_candidates(&self, ctx: Ctx, input: RerankInput) -> Decision<RerankVerdict> {
        Box::pin(async move { cancellable(&ctx, async { Ok(rank(&input)) }).await })
    }
}

fn rank(input: &RerankInput) -> RerankVerdict {
    let query = normalized(&input.query);
    let subject = query.strip_prefix("the ").unwrap_or(&query);
    let subject = subject.strip_suffix(" button").unwrap_or(subject);
    let mut best = 0;
    let mut winner = RerankVerdict::Uncertain;
    for (index, label) in input.candidates.iter().enumerate() {
        let label = normalized(label);
        if label.is_empty() {
            continue;
        }
        let score = if label == query {
            2
        } else if label == subject {
            1
        } else {
            continue;
        };
        if score > best {
            best = score;
            winner = RerankVerdict::Selected { index };
        } else if score == best {
            winner = RerankVerdict::Uncertain;
        }
    }
    winner
}

fn compare(before: &RgbaImage, after: &RgbaImage) -> Verdict {
    if before.dimensions() != after.dimensions() || before.is_empty() {
        return Verdict::Uncertain {
            reason: "Incompatible frame geometry".into(),
        };
    }
    let a = FrameSignature::new(before);
    let b = FrameSignature::new(after);
    let delta: u64 = a
        .luma
        .iter()
        .zip(b.luma.iter())
        .map(|(a, b)| u64::from(a.abs_diff(*b)))
        .sum();
    let mean = delta as f64 / a.luma.len() as f64;
    let reason = format!("Mean luminance change {mean:.2}");
    // Reserve a positive local verdict for a large transition on the 0..255 scale.
    if mean >= 96.0 {
        Verdict::Confirmed { reason }
    } else if delta == 0
        && before
            .pixels()
            .zip(after.pixels())
            .all(|(a, b)| a.0[..3] == b.0[..3])
    {
        Verdict::Contradicted { reason }
    } else {
        Verdict::Uncertain { reason }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classify_strips_the_longest_wake_word_once() {
        use AddressabilityVerdict::*;

        let mut decider = LocalDecider {
            wake_words: vec![
                "Hey".into(),
                "Hey Dive".into(),
                "Desk".into(),
                "小助手".into(),
            ],
        };
        for _ in 0..2 {
            for (text, expected) in [
                ("  HEY   Dive，click Save!", Command),
                ("Hey, Hey Dive, click Save!", Uncertain),
                ("Desktop click Save", Ignore),
                ("say Desk, click Save", Ignore),
                ("Desk: click Save", Command),
                ("小助手点击保存", Command),
                ("小助手！", Ignore),
            ] {
                assert_eq!(decider.classify(text, &[]), expected, "{text}");
            }
            decider.wake_words.reverse();
        }
    }

    #[test]
    fn equal_luminance_distinguishes_one_rgb_level_from_alpha_only() {
        let image = |rgba| RgbaImage::from_pixel(1, 1, image::Rgba(rgba));
        let before = image([0, 0, 0, 255]);
        assert!(matches!(
            compare(&before, &image([0, 0, 1, 255])),
            Verdict::Uncertain { .. }
        ));
        assert!(matches!(
            compare(&before, &image([0, 0, 0, 0])),
            Verdict::Contradicted { .. }
        ));
    }

    #[test]
    fn classify_handles_hindi_and_kannada_commands_and_chatter() {
        use AddressabilityVerdict::*;

        let decider = LocalDecider {
            wake_words: vec!["Sankalpa".into()],
        };
        for (text, expected) in [
            ("Sankalpa नोटपैड खोलो।", Command),
            ("Sankalpa, कृपया फाइल सहेजो", Command),
            ("Sankalpa बंद करो", Command),
            ("Sankalpa नमस्ते", Ignore),
            ("Sankalpa मैं ठीक हूँ", Ignore),
            ("Sankalpa। ನೋಟ್‌ಪ್ಯಾಡ್ ತೆರೆಯಿರಿ", Command),
            ("Sankalpa ದಯವಿಟ್ಟು ಕ್ಲಿಕ್ ಮಾಡಿ", Command),
            ("Sankalpa ನಿಲ್ಲಿಸಿ", Command),
            ("Sankalpa ನಮಸ್ಕಾರ", Ignore),
            ("Sankalpa ನಾನು ಬರುತ್ತೇನೆ", Ignore),
        ] {
            assert_eq!(decider.classify(text, &[]), expected, "{text}");
        }
    }
}
