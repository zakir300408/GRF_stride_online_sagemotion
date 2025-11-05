import numpy as np
from collections import deque
import itertools
from .const import PRE_STATIONARY, POST_STATIONARY, WAIT_PREDICTION, PREDICTION_DONE, GRAVITY

def get_mag(data, sensor_name):
    mag = np.linalg.norm([data[f"{sensor_name}{axis}"] for axis in "XYZ"], ord=2)
    if sensor_name == "Accel":
        mag = np.abs(mag - GRAVITY)
    return mag

def all_under_thd(mags, thd):
    return all([mag < thd for mag in mags])


class GaitPhase:
    def __init__(self, step_sensitivity=60):
        self.gyr_thd = step_sensitivity
        self.current_phase = PRE_STATIONARY
        self.stationary_check_len = 5
        self.gyr_magnitude = deque(maxlen=self.stationary_check_len)
        self.data_buffer = deque(maxlen=210)
        self.first_strike_package = 0
        self.second_strike_package = 0
        self.is_first_strike = True
        self.min_step_distance = 65
        self.max_step_distance = 190 

    def update_gaitphase(self, r_foot_data):
        self.data_buffer.append((r_foot_data['Package'], r_foot_data['GyroX']))
        if self.current_phase == PRE_STATIONARY:
            self.gyr_magnitude.append(get_mag(r_foot_data, 'Gyro'))
            
            if len(self.gyr_magnitude) < self.stationary_check_len:
                return

            if all_under_thd(self.gyr_magnitude, self.gyr_thd):
                self.gyr_magnitude.clear()
                
                for i_sample in range(len(self.data_buffer)-1, 0, -1):
                    if self.data_buffer[i_sample][1] < - self.gyr_thd:
                        slice_to_search = list(itertools.islice(self.data_buffer, i_sample, len(self.data_buffer)))
                        buffer_data = np.array(slice_to_search)
                        strike_index = np.argmin(buffer_data[:, 1]) 
                        
                        if self.is_first_strike:
                            self.first_strike_package = buffer_data[strike_index, 0]
                            print(f"First strike detected at package {self.first_strike_package}")
                            self.is_first_strike = False
                            self.current_phase = POST_STATIONARY
                        else:
                            self.second_strike_package = buffer_data[strike_index, 0]
                            print(f"Second strike detected at package {self.second_strike_package}")
                            print(f"Stride: {self.second_strike_package - self.first_strike_package}")
                            package_distance = self.second_strike_package - self.first_strike_package
                            # Updated stride validation
                            if (package_distance >= self.min_step_distance and 
                                package_distance <= self.max_step_distance):
                                self.current_phase = WAIT_PREDICTION
                            else:
                                # Reset if stride is too long or too short
                                self.first_strike_package = self.second_strike_package
                                self.current_phase = POST_STATIONARY
                        break
                return

        elif self.current_phase == POST_STATIONARY:
            if r_foot_data['GyroX'] < - self.gyr_thd:
                self.current_phase = PRE_STATIONARY
                return

        elif self.current_phase == WAIT_PREDICTION:
            return

        elif self.current_phase == PREDICTION_DONE:
            self.first_strike_package = self.second_strike_package 
            self.second_strike_package = 0
            self.current_phase = POST_STATIONARY
            return
