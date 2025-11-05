# core.py
from sage.base_app import BaseApp
from .GRFPredictor import GRFPredictor
from .gait_phase import GaitPhase
from .const import R_FOOT

class Core(BaseApp):
    def __init__(self, my_sage):
        BaseApp.__init__(self, my_sage, __file__)

        self.gait_phase = GaitPhase(self.config['step_sensitivity'])
        self.grf_predictor = GRFPredictor(
            weight=self.config['weight'],
            inference_dir=self.config.get('inference_dir', 'inference_models'),
            preferred_device=self.config.get('preferred_device', 'auto'),
            multiply_by_weight=self.config.get('multiply_by_weight', True),
        )
        self.time_now = 0.0

        # Feedback (optional)
        self.feedback_enabled  = self.config.get('feedback_enabled', False)
        self.feedback_target   = self.config.get('feedback_target', 'LGRF_z')  # can be any of L/R x,y,z
        self.feedback_duration = self.info['feedback_duration']
        self.max_threshold     = self.config.get('max_threshold', 1500.0)
        self.min_threshold     = self.config.get('min_threshold', 0.0)

        if len(self.info['feedback']) == 0:
            self.max_feedback_node = self.info['sensors'].index('L_FOOT')
            self.min_feedback_node = self.info['sensors'].index('R_FOOT')
            self.feedback_on  = self.my_sage.sensor_vibration_on
            self.feedback_off = self.my_sage.sensor_vibration_off
        else:
            self.max_feedback_node = self.info['feedback'].index('max_feedback_node')
            self.min_feedback_node = self.info['feedback'].index('min_feedback_node')
            self.feedback_on  = self.my_sage.feedback_vibration_on
            self.feedback_off = self.my_sage.feedback_vibration_off

    def run_in_loop(self):
        data = self.my_sage.get_next_data()
        self.gait_phase.update_gaitphase(data[R_FOOT])

        # Each item: [packet, Lx, Ly, Lz, Rx, Ry, Rz, stance_flag, max_dict]
        data_and_grfs_list = self.grf_predictor.update_stream(data, self.gait_phase)

        if data_and_grfs_list:
            for (
                packet,
                lgrf_x, lgrf_y, lgrf_z,
                rgrf_x, rgrf_y, rgrf_z,
                stance_flag,
                max_grf_dict
            ) in data_and_grfs_list:
                # tick (replace with actual dt if available)
                self.time_now += 0.01

                my_data = {
                    'time': [self.time_now],
                    'LGRF_x': [lgrf_x], 'LGRF_y': [lgrf_y], 'LGRF_z': [lgrf_z],
                    'RGRF_x': [rgrf_x], 'RGRF_y': [rgrf_y], 'RGRF_z': [rgrf_z],
                    'Stance_Flag': [stance_flag],
                    'gait_phase': [int(self.gait_phase.current_phase - 300)],
                }

                # Optional vibration feedback
                if self.feedback_enabled and max_grf_dict:
                    v = max_grf_dict.get(self.feedback_target)
                    if v is not None:
                        if v > self.max_threshold:
                            self.feedback_on(self.max_feedback_node, self.feedback_duration)
                        elif v < self.min_threshold:
                            self.feedback_on(self.min_feedback_node, self.feedback_duration)
                        else:
                            self.feedback_off(self.max_feedback_node)
                            self.feedback_off(self.min_feedback_node)

                self.my_sage.send_stream_data(packet, my_data)
                self.my_sage.save_data(packet, my_data)

        return True
