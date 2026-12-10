use tokbench_core::{unsupported, Build, Class, Engine, Ids, Info, Model, Padding, Unsupported};

pub struct Adapter {
    tok: tokie::Tokenizer,
    ends: Vec<usize>,
    threads: usize,
}

impl Build for Adapter {
    fn build(model: &Model) -> Result<Box<dyn Engine>, Unsupported> {
        let json = model.tokenizer_json();
        if !json.exists() {
            return Err(Unsupported("no tokenizer.json".into()));
        }
        let tok = tokie::Tokenizer::open(&json)
            .map_err(|e| Unsupported(format!("tokie cannot load this config: {e}")))?;
        Ok(Box::new(Adapter {
            tok,
            ends: Vec::new(),
            threads: 1,
        }))
    }
}

impl Engine for Adapter {
    fn info(&self) -> Info {
        Info {
            name: "tokie",
            version: "0.2.1",
            lang: "rust",
            class: Class::Native,
            url: "https://github.com/feyninc/tokie",
            also_computes: "",
            internally_parallel: self.threads > 1,
        }
    }

    fn encode(&mut self, text: &str, out: &mut Ids) {
        // On failure `out` stays short, which changes the id hash, so the
        // verification gate reports it instead of it passing as a fast run.
        let _ = self.tok.encode(text, out);
    }

    fn has_native_batch(&self) -> bool {
        true
    }

    fn set_threads(&mut self, threads: usize) -> bool {
        if threads == 0 {
            return false;
        }
        self.tok.threads(threads);
        self.threads = threads;
        true
    }

    fn encode_batch(&mut self, texts: &[&str], out: &mut Ids) {
        self.ends.clear();
        let _ = self.tok.batch(texts, out, &mut self.ends);
    }

    // 0.2 pads one sequence to a fixed length (`Plus::pad`), not a batch to
    // its longest member.
    fn set_padding(&mut self, padding: Padding) -> bool {
        matches!(padding, Padding::Off)
    }

    fn decode(&mut self, ids: &[u32], out: &mut String) -> Result<(), Unsupported> {
        match self.tok.decode(ids, out, tokie::Specials::Keep) {
            Ok(()) => Ok(()),
            Err(e) => unsupported(format!("decode failed: {e}")),
        }
    }
}
