"""Skip only unconsumed RGB renders while preserving native sensor sampling clocks."""

from contextlib import contextmanager


class ReplanCameras:
    def __init__(self, env):
        self.render = True
        self.original = {}
        self.observables = {}
        for name in ("agentview_image", "robot0_eye_in_hand_image"):
            observable = env.env._observables[name]
            original = observable._sensor
            self.original[name] = original
            self.observables[name] = observable

            def sensor(cache, original=original, observable=observable):
                return original(cache) if self.render else observable.obs

            sensor.__modality__ = original.__modality__
            # Keep native update/filter/delay clocks running; disabling resets those clocks.
            observable.set_sensor(sensor)

    def close(self):
        for name, observable in self.observables.items():
            observable.set_sensor(self.original[name])


@contextmanager
def camera_scope(env, enabled):
    camera = ReplanCameras(env) if enabled else None
    try:
        yield camera
    finally:
        if camera is not None:
            camera.close()
