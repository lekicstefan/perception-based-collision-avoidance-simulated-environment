from server.output.config import MessageConfig
from server.output.message_book import MessageBook
from server.pipeline.frame import Frame


class MessageStage:
    name = "message"

    def __init__(self, config: MessageConfig):
        self.book = MessageBook(config.min_brake)

    def process(self, frame: Frame) -> None:
        for oid in frame.removed:
            self.book.remove(oid)
        for oid, stop in frame.risks.items():
            self.book.offer(oid, stop, frame.header.speed, frame.bundle.odometer)
        frame.message = self.book.nearest()