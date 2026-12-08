use super::*;

fn searches(titles: &[usize]) -> Vec<(Vec<u32>, usize, String)> {
    titles
        .iter()
        .map(|&t| (vec![0, 2], t, "mood".to_owned()))
        .collect()
}

#[test]
fn no_batch_holds_one_title_twice_and_every_search_is_dealt_once() {
    // Ten searches for title 0, one each for ten others: title 0 needs ten batches.
    let mut titles = vec![0; 10];
    titles.extend(1..=10);
    let all = searches(&titles);
    let batches = batches(&all, 4, 7);
    let mut dealt: Vec<usize> = batches.iter().flatten().copied().collect();
    dealt.sort_unstable();
    assert_eq!(dealt, (0..20).collect::<Vec<_>>());
    for batch in &batches {
        assert!(batch.len() <= 4);
        let mut seen = HashSet::new();
        assert!(batch.iter().all(|&i| seen.insert(all[i].1)), "{batch:?}");
    }
    assert_eq!(batches.len(), 10);
}

#[test]
fn each_round_deals_a_different_order_the_same_way_every_time() {
    let all = searches(&(0..50).collect::<Vec<_>>());
    assert_eq!(batches(&all, 8, 1), batches(&all, 8, 1));
    assert_ne!(batches(&all, 8, 1), batches(&all, 8, 2));
}

#[test]
fn about_one_title_in_twenty_is_held_back_by_its_id() {
    let held_back = (0..10_000)
        .filter(|i| held(&format!("g01-t{i}-film-0")))
        .count();
    assert!((400..600).contains(&held_back), "{held_back}");
    assert_eq!(held("g01-t3-film-0"), held("g01-t3-film-0"));
}

#[test]
fn a_mood_goes_with_its_first_title_and_links_only_titles_on_its_side() {
    let placed: std::collections::HashMap<&str, (bool, usize)> = [
        ("a", (false, 0)),
        ("b", (false, 1)),
        ("c", (true, 0)),
        ("d", (false, 2)),
        ("e", (false, 3)),
    ]
    .into();
    let ids = |list: &[&str]| -> Vec<String> { list.iter().map(|&s| s.to_owned()).collect() };
    let (back, at, links) = mood_links(&placed, &ids(&["b", "c", "a"]), &ids(&["d"]), &ids(&["e"]))
        .unwrap()
        .unwrap();
    assert_eq!((back, at), (false, 1));
    assert_eq!(
        links,
        Links {
            also: vec![0],
            unsure: vec![2],
            not: vec![3]
        }
    );
    let (back, _, links) = mood_links(&placed, &ids(&["c", "a"]), &[], &[])
        .unwrap()
        .unwrap();
    assert!(back);
    assert!(links.also.is_empty());
    assert!(mood_links(&placed, &[], &[], &[]).unwrap().is_none());
    assert!(mood_links(&placed, &ids(&["a", "zz"]), &[], &[]).is_err());
}
