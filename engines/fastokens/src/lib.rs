use tokbench_core::{unsupported, Build, Class, Engine, Ids, Info, Model, Unsupported};

pub struct Adapter {
    tok: fastokens::Tokenizer,
}

impl Build for Adapter {
    fn build(model: &Model) -> Result<Box<dyn Engine>, Unsupported> {
        let path = model.tokenizer_json();
        if !path.exists() {
            return Err(Unsupported("no tokenizer.json".into()));
        }
        let tok = fastokens::Tokenizer::from_file(&path)
            .map_err(|e| Unsupported(format!("fastokens cannot load this config: {e}")))?;
        Ok(Box::new(Adapter { tok }))
    }
}

impl Engine for Adapter {
    fn info(&self) -> Info {
        Info {
            name: "fastokens",
            version: "0.3.7",
            lang: "rust",
            class: Class::Native,
            url: "https://github.com/Atero-ai/fastokens",
            also_computes: "",
            internally_parallel: fastokens::fanout::threads() > 1,
        }
    }

    fn encode(&mut self, text: &str, out: &mut Ids) {
        if let Ok(ids) = self.tok.encode_ordinary(text) {
            out.extend_from_slice(&ids);
        }
    }

    fn has_native_batch(&self) -> bool {
        true
    }

    // Unlike 0.3.1 (rayon), 0.3.7 batches on its own process-wide pool, sized
    // once from `FASTOKENS_BPE_THREADS` or the core count, not on rayon. Only
    // that width can be honoured.
    fn set_threads(&mut self, threads: usize) -> bool {
        threads == fastokens::fanout::threads()
    }

    fn encode_batch(&mut self, texts: &[&str], out: &mut Ids) {
        if let Ok(batch) = self.tok.encode_batch(texts, false) {
            for ids in &batch {
                out.extend_from_slice(ids);
            }
        }
    }

    fn decode(&mut self, ids: &[u32], out: &mut String) -> Result<(), Unsupported> {
        match self.tok.decode(ids, false) {
            Ok(s) => {
                out.push_str(&s);
                Ok(())
            }
            Err(e) => unsupported(format!("decode failed: {e}")),
        }
    }
}
