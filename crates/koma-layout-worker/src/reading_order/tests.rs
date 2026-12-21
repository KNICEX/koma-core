use super::{
    ReadingOrder,
    Tree::{self, *},
};
use crate::{Panel, Point};

fn rows(y: f64, a: Tree, b: Tree) -> Tree {
    Rows([y, y], Box::new([a, b]))
}
fn columns(a: Tree, b: Tree) -> Tree {
    Columns(Box::new([a, b]))
}

#[test]
fn three_rows_win_even_when_the_decoder_split_columns_first() {
    let left = rows(200., Leaf, rows(430., Leaf, Leaf));
    let right = rows(435., rows(195., Leaf, Leaf), Leaf);
    let result = columns(left, right).reading_order();
    assert_eq!(result.rtl, [3, 0, 4, 1, 5, 2]);
    assert_eq!(result.ltr, [0, 3, 1, 4, 2, 5]);
}

#[test]
fn angled_row_uses_facing_ends_across_three_columns() {
    let pair = |ends| Rows(ends, Box::new([Leaf, Leaf]));
    let left = columns(pair([280., 325.]), pair([320., 370.]));
    let result = columns(left, pair([370., 415.])).reading_order();
    assert_eq!(result.rtl, [4, 2, 0, 5, 3, 1]);
    assert_eq!(result.ltr, [0, 2, 4, 1, 3, 5]);
}

#[test]
fn unmatched_cuts_stay_local_until_a_common_row_boundary() {
    let left = rows(480., Leaf, rows(620., Leaf, Leaf));
    let right = rows(260., Leaf, rows(480., Leaf, Leaf));
    let result = columns(left, right).reading_order();
    assert_eq!(result.rtl, [3, 4, 0, 5, 1, 2]);
    assert_eq!(result.ltr, [0, 3, 4, 1, 2, 5]);
}

#[test]
fn nested_stack_stays_beside_a_tall_panel() {
    let stack = rows(180., Leaf, columns(Leaf, Leaf));
    let result = rows(460., columns(stack, Leaf), Leaf).reading_order();
    assert_eq!(result.rtl, [3, 0, 2, 1, 4]);
    assert_eq!(result.ltr, [0, 1, 2, 3, 4]);
}

#[test]
fn a_tall_outer_panel_does_not_break_the_adjacent_grid() {
    let pair = || rows(380., Leaf, Leaf);
    for (tree, tall_x, rtl, ltr) in [
        (
            columns(pair(), columns(pair(), Leaf)),
            200,
            [4, 2, 0, 3, 1],
            [0, 2, 1, 3, 4],
        ),
        (
            columns(columns(Leaf, pair()), pair()),
            0,
            [3, 1, 4, 2, 0],
            [0, 1, 3, 2, 4],
        ),
    ] {
        let order = tree.reading_order();
        assert_eq!(order.rtl, rtl);
        assert_eq!(order.ltr, ltr);
        let mut panels = vec![];
        for x in [0, 100, 200] {
            if x == tall_x {
                panels.push(rect(x, 0, 100, 200));
            } else {
                panels.extend([rect(x, 0, 100, 100), rect(x, 100, 100, 100)]);
            }
        }
        assert_eq!(ReadingOrder::from_panels(&panels).unwrap(), order);
    }
}

fn rect(x: i32, y: i32, w: i32, h: i32) -> Panel {
    Panel {
        points: vec![
            Point { x, y },
            Point { x: x + w, y },
            Point { x: x + w, y: y + h },
            Point { x, y: y + h },
        ],
    }
}

#[test]
fn shuffled_edits_prefer_rows_even_with_wider_column_gaps() {
    let panels = [
        rect(180, 100, 100, 100),
        rect(0, 0, 100, 100),
        rect(0, 100, 100, 100),
        rect(180, 0, 100, 100),
    ];
    let result = ReadingOrder::from_panels(&panels).unwrap();
    assert_eq!(result.rtl, [3, 1, 0, 2]);
    assert_eq!(result.ltr, [1, 3, 2, 0]);
}

#[test]
fn edited_stack_and_tall_panel_share_a_boundary() {
    let panels = [
        rect(0, 0, 100, 200),
        rect(100, 100, 100, 100),
        rect(100, 0, 100, 100),
        rect(0, 200, 200, 100),
    ];
    let result = ReadingOrder::from_panels(&panels).unwrap();
    assert_eq!(result.rtl, [2, 1, 0, 3]);
    assert_eq!(result.ltr, [0, 2, 1, 3]);
}

#[test]
fn overlapping_boxes_keep_the_bottom_panel_last() {
    let panels = [
        rect(0, 0, 340, 140),
        rect(0, 110, 130, 230),
        rect(100, 95, 140, 220),
        rect(210, 85, 130, 220),
        rect(0, 270, 340, 150),
    ];
    let result = ReadingOrder::from_panels(&panels).unwrap();
    assert_eq!(result.rtl, [0, 3, 2, 1, 4]);
    assert_eq!(result.ltr, [0, 1, 2, 3, 4]);
}

#[test]
fn empty_and_invalid_edits() {
    assert_eq!(
        ReadingOrder::from_panels(&[]).unwrap(),
        ReadingOrder::default()
    );
    assert!(ReadingOrder::from_panels(&[Panel { points: vec![] }]).is_err());
    assert!(ReadingOrder::from_panels(&[rect(0, 0, 0, 1)]).is_err());
}
