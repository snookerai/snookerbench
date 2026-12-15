import unittest

import numpy as np

from keypoints import extract_paths


def rows(xy):
    return [dict(track_x=float(x), track_y=float(y), relative_time_sec=i / 25,
                 source_pts_sec=i / 25, frame_index=i, segment_id="1",
                 model_visible=True, point_status="model_visible") for i, (x, y) in enumerate(xy)]


class KeypointTests(unittest.TestCase):
    def test_two_shots_in_one_view_are_split_by_sustained_rest(self):
        xy = [(100,100)] * 30
        xy += [(100+i*5,100) for i in range(1,31)]
        xy += [(250,100)] * 40
        xy += [(250,100+i*5) for i in range(1,31)]
        xy += [(250,250)] * 30
        paths = extract_paths(rows(xy),1920,1080)
        self.assertEqual(len(paths),2)
        self.assertTrue(all(p['p1_has_preceding_rest'] and p['ends_at_rest'] for p in paths))
        self.assertLess(paths[0]['end_frame'],paths[1]['start_frame'])

    def test_stationary_ball_does_not_produce_a_fake_shot(self):
        self.assertEqual(extract_paths(rows([(100, 100)] * 100), 1920, 1080), [])

    def test_rest_start_bend_and_rest_end_are_ordered_observations(self):
        xy = [(100, 100)] * 25
        xy += [(100 + i * 5, 100) for i in range(1, 31)]
        xy += [(250, 100 + i * 5) for i in range(1, 31)]
        xy += [(250, 250)] * 25
        paths = extract_paths(rows(xy), 1920, 1080)
        self.assertEqual(len(paths), 1)
        points = paths[0]["points"]
        self.assertEqual(points[0]["kind"], "stationary_start")
        self.assertEqual(points[-1]["kind"], "rest_end")
        self.assertTrue(any(p["kind"] == "ball_contact_or_turn_candidate" for p in points[1:-1]))
        self.assertEqual([p["frame_index"] for p in points], sorted(p["frame_index"] for p in points))
        self.assertTrue(all(not p["contact_verified"] for p in points))

    def test_straight_motion_gets_a_sample_not_a_fabricated_collision(self):
        paths = extract_paths(rows([(100 + i * 5, 100) for i in range(50)]), 1920, 1080)
        self.assertEqual(len(paths), 1)
        points = paths[0]["points"]
        self.assertEqual(len(points), 3)
        self.assertEqual(points[1]["kind"], "path_sample")
        self.assertFalse(paths[0]["p1_has_preceding_rest"])

    def test_near_table_edge_turn_is_only_a_cushion_candidate(self):
        xy = [(100 + 5 * i, 100) for i in range(31)]
        xy += [(250 - 5 * i, 100 + 3 * i) for i in range(1, 31)]
        polygon = np.array([(0, 0), (260, 0), (260, 300), (0, 300)], dtype=float)
        points = extract_paths(rows(xy), 1920, 1080, polygon)[0]["points"]
        self.assertTrue(any(p["kind"] == "cushion_contact_candidate" for p in points))

    def test_gap_and_camera_segment_are_not_bridged(self):
        data = rows([(100 + i * 5, 100) for i in range(80)])
        data[39]["track_x"] = None
        for row in data[60:]:
            row["segment_id"] = "2"
        paths = extract_paths(data, 1920, 1080)
        self.assertEqual(len(paths), 3)
        for path in paths:
            self.assertFalse(path["start_frame"] < 39 < path["end_frame"])
            self.assertFalse(path["start_frame"] < 60 <= path["end_frame"])


if __name__ == "__main__":
    unittest.main()
