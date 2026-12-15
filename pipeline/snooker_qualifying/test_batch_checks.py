import unittest
from batch_checks import detection_roi, normalized_windows, terminal_search_end
from labels import link_next_colours, validate_shots
from rest_repair import confirmed_final_stroke


class BatchBoundaryTests(unittest.TestCase):
    def test_overlap_is_decoded_once_in_source_order(self):
        self.assertEqual(normalized_windows([[5, 9], [1, 6], [12, 14]]), [[1, 9], [12, 14]])

    def test_invalid_windows_rejected(self):
        for windows in ([], [[2, 1]], [[-1, 2]], [[0, float('nan')]]):
            with self.subTest(windows=windows), self.assertRaises(ValueError):
                normalized_windows(windows)

    def test_odd_crop_keeps_original_field_parity(self):
        self.assertEqual(detection_roi([[400, 301], [1500, 301], [1700, 950], [200, 950]], 0),
                         [150, 250, 1750, 1000])

    def test_nonconvex_calibration_rejected(self):
        with self.assertRaises(ValueError):
            detection_roi([[0, 0], [100, 100], [100, 0], [0, 100]])

    def test_unknown_next_onset_does_not_borrow_next_stroke(self):
        shots = [dict(id='shot-001'), dict(id='shot-002', score_time_s=50)]
        end = terminal_search_end(shots[0], shots, [dict(time_s=90)],
                                  dict(accepted_observations=[dict(time_s=10)]))
        self.assertAlmostEqual(end, 10.001)

    def test_boundary_uses_next_record_even_when_id_skipped(self):
        shots = [dict(id='shot-001'), dict(id='shot-003', strike_time_s=20)]
        self.assertAlmostEqual(terminal_search_end(shots[0], shots, [dict(time_s=90)], {}), 19.6)

    def test_final_proof_requires_frame_identity(self):
        shot = dict(id='shot-036')
        proof = dict(shot_id='shot-036', frame_completed=True, no_further_strokes=True, evidence='reviewed')
        self.assertIsNone(confirmed_final_stroke(shot, [shot], proof))

    def test_unpadded_later_id_vetoes_final_proof(self):
        shot = dict(id='shot-9', frame=12)
        proof = dict(shot_id='shot-9', frame=12, frame_completed=True, no_further_strokes=True, evidence='reviewed')
        self.assertIsNone(confirmed_final_stroke(shot, [shot, dict(id='shot-10', frame=12)], proof))

    def test_filtered_shot_list_cannot_link_over_missing_id(self):
        shots = [dict(id='shot-001', visit_id='v', ball_class='red'),
                 dict(id='shot-004', visit_id='v', target_colour='black', adjacency_verified=True,
                      target_evidence_status='observed')]
        self.assertIsNone(link_next_colours(shots)[0]['next_colour_after_red'])

    def test_unknown_strike_is_reported_not_typeerror(self):
        self.assertIn(('s', 'input_strike_unresolved'),
                      validate_shots([dict(id='s', pre_image_time_s=10, strike_time_s=None)]))
