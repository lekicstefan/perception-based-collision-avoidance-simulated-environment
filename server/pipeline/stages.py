from server.clustering.stage import ClusteringStage
from server.collision.stage import CollisionStage
from server.danger.drive_script import DriveScript
from server.geometry.calibration import Calibration
from server.input.stage import RangeImageStage
from server.output.stage import MessageStage
from server.pipeline.config import ProcessorConfig
from server.pipeline.load_stage import LoadStage
from server.prediction.stage import PredictionStage
from server.preprocessing.building.stage import BuildingStage
from server.preprocessing.ground.stage import GroundStage
from server.response.stage import ResponseStage
from server.signs.stage import SignStage
from server.signs.response_stage import SignResponse
from server.tracking.stage import TrackingStage


def build_stages(calibration_json: dict, config: ProcessorConfig, script: str, load_ms: float) -> list:
    """The pipeline, in the order the stages run."""
    calibration = Calibration.from_dict(calibration_json)
    stages = [
        RangeImageStage(calibration, config.input),                             # input
        GroundStage(calibration, calibration_json, config.ground, config.debug),  # preprocessing
        BuildingStage(calibration, config.building),
        ClusteringStage(calibration, config.clustering, config.debug),         # clustering
        *([SignStage(calibration, config.signs, config.debug)] if config.signs.enabled else []),   # road signs
        TrackingStage(calibration, config.tracking, config.debug),             # tracking
        PredictionStage(config.prediction, config.debug),                      # track prediction
        CollisionStage(config.collision, config.debug),                        # collision prediction
    ]
    if script == "drive":
        stages.append(DriveScript())                                            # response decision (stand-in)
    else:
        stages.append(ResponseStage(config.response, config.debug))             # response decision
    if load_ms > 0:
        stages.append(LoadStage(load_ms))
    if config.signs.enabled:
        stages.append(SignResponse(config.signs, config.collision))
    stages.append(MessageStage(config.messages))                                # output
    return stages