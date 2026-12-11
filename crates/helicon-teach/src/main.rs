//! Asks an open teacher model for invented training data, through files. It reads and writes
//! local files only.
//!
//! ```text
//! helicon-teach topics <folder>
//! helicon-teach titles <folder>
//! helicon-teach searches <folder>
//! helicon-teach moods <folder>
//! helicon-teach judge <folder>
//! helicon-teach across <folder>
//! helicon-teach facts <folder>
//! helicon-teach collect <folder> <test set> <encoder folder> <out.json>
//! helicon-teach mix-genres <folder>
//! helicon-teach mix-descriptions <folder>
//! helicon-teach mix-labels <folder>
//! helicon-teach mix-collect <folder> <encoder folder> <out.json>
//! ```
//!
//! `topics`, `titles`, `searches`, `moods`, `judge`, `across` and `facts` each write one round
//! of requests into `<folder>/<round>/requests`, from the answers to the rounds before: `moods`,
//! `across` (searches in a language other than the title's) and `facts` (genres and keywords)
//! from the titles, and `judge`, a second opinion on the moods, from the moods. Something outside
//! Helicon posts each request to the teacher and saves the reply in `<folder>/<round>/answers`
//! under the same name (see the README). `collect` gathers every answer, drops what comes
//! close to the test set, and writes the training set.
//!
//! The `mix-` rounds teach the mix head (`helicon_models::mix_rules`): `mix-genres` asks for
//! music genre names as libraries tag them, `mix-descriptions` for descriptions of mixes in
//! many languages, and `mix-labels`, from both, for what each description asks of a mix.
//! `mix-collect` holds back one genre name in six and one description in seven, drops
//! training descriptions too like a held-back one, encodes everything with the text encoder
//! and writes the set `helicon-train mix-rules` and `helicon-eval mix-rules` read.

#![allow(
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "a command-line tool reports on its terminal"
)]

use std::path::Path;
use std::process::ExitCode;

mod collect;
mod encode;
mod exchange;
mod mix_set;
mod mixes;
mod prompts;
mod stages;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let result = match args.as_slice() {
        [command, folder] if command == "topics" => stages::ask_topics(Path::new(folder)),
        [command, folder] if command == "titles" => stages::ask_titles(Path::new(folder)),
        [command, folder] if command == "searches" => stages::ask_searches(Path::new(folder)),
        [command, folder] if command == "moods" => stages::ask_moods(Path::new(folder)),
        [command, folder] if command == "judge" => stages::ask_judge(Path::new(folder)),
        [command, folder] if command == "across" => stages::ask_across(Path::new(folder)),
        [command, folder] if command == "facts" => stages::ask_facts(Path::new(folder)),
        [command, folder, test_set, encoder, out] if command == "collect" => collect::run(
            Path::new(folder),
            Path::new(test_set),
            Path::new(encoder),
            Path::new(out),
        ),
        [command, folder] if command == "mix-genres" => mixes::ask_genres(Path::new(folder)),
        [command, folder] if command == "mix-descriptions" => {
            mixes::ask_descriptions(Path::new(folder))
        }
        [command, folder] if command == "mix-labels" => mixes::ask_labels(Path::new(folder)),
        [command, folder, encoder, out] if command == "mix-collect" => {
            mix_set::run(Path::new(folder), Path::new(encoder), Path::new(out))
        }
        _ => {
            eprintln!("usage: helicon-teach topics <folder>");
            eprintln!("       helicon-teach titles <folder>");
            eprintln!("       helicon-teach searches <folder>");
            eprintln!("       helicon-teach moods <folder>");
            eprintln!("       helicon-teach judge <folder>");
            eprintln!("       helicon-teach across <folder>");
            eprintln!("       helicon-teach facts <folder>");
            eprintln!(
                "       helicon-teach collect <folder> <test set> <encoder folder> <out.json>"
            );
            eprintln!("       helicon-teach mix-genres <folder>");
            eprintln!("       helicon-teach mix-descriptions <folder>");
            eprintln!("       helicon-teach mix-labels <folder>");
            eprintln!("       helicon-teach mix-collect <folder> <encoder folder> <out.json>");
            return ExitCode::from(2);
        }
    };
    match result {
        Ok(report) => {
            println!("{report}");
            ExitCode::SUCCESS
        }
        Err(why) => {
            eprintln!("helicon-teach: {why}");
            ExitCode::FAILURE
        }
    }
}
