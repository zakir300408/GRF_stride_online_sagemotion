# const.py
PRE_STATIONARY, POST_STATIONARY, WAIT_PREDICTION, PREDICTION_DONE = range(300, 304)
GAIT_PHASES = {
    300: 'Pre-Stationary',
    301: 'Post-Stationary',
    302: 'Wait Prediction',
    303: 'Prediction Done',
}

# IMPORTANT: these segments must match the final model training setup
IMU_LIST = ['L_FOOT', 'R_FOOT', 'L_SHANK', 'R_SHANK', 'PELVIS']
L_FOOT, R_FOOT, L_SHANK, R_SHANK, PELVIS = range(5)

# Streaming field keys present per sensor packet
IMU_FIELDS = ['AccelX', 'AccelY', 'AccelZ', 'GyroX', 'GyroY', 'GyroZ']

MAX_BUFFER_LEN = 210           # rolling stream buffer size
DATA_MARGIN_AFTER_STEP = 20    # frames after the second strike to include
GRAVITY = 9.81
