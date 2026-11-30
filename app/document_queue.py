from dataclasses import dataclass

import boto3
from botocore.config import Config

from app import config


@dataclass
class ReceivedMessage:
    body: str
    receipt_handle: str  # needed to delete exactly this delivery


class SqsDocumentQueue:
    """The two SQS queues of document processing. Credentials come from the ECS task role."""

    def __init__(self, jobs_url: str, results_url: str, region: str) -> None:
        self._jobs_url = jobs_url
        self._results_url = results_url
        # short timeouts: a database row is locked while a job is being sent.
        # read_timeout must stay above the long polling wait (20 seconds at most)
        self._client = boto3.client(
            "sqs",
            region_name=region,
            config=Config(connect_timeout=3, read_timeout=25, retries={"max_attempts": 2}),
        )

    def send_job(self, body: str) -> None:
        self._client.send_message(QueueUrl=self._jobs_url, MessageBody=body)

    def receive_results(self, wait_seconds: int) -> list[ReceivedMessage]:
        response = self._client.receive_message(
            QueueUrl=self._results_url, MaxNumberOfMessages=10, WaitTimeSeconds=wait_seconds
        )
        return [ReceivedMessage(item["Body"], item["ReceiptHandle"]) for item in response.get("Messages", [])]

    def delete_result(self, receipt_handle: str) -> None:
        self._client.delete_message(QueueUrl=self._results_url, ReceiptHandle=receipt_handle)


def get_document_queue() -> SqsDocumentQueue:
    return SqsDocumentQueue(config.DOCUMENT_JOBS_QUEUE_URL, config.DOCUMENT_RESULTS_QUEUE_URL, config.SQS_REGION)


def get_generation_queue() -> SqsDocumentQueue:
    """The pair of queues of the LLM Lambda: the same operations, other URLs."""
    return SqsDocumentQueue(config.LLM_JOBS_QUEUE_URL, config.LLM_RESULTS_QUEUE_URL, config.SQS_REGION)
