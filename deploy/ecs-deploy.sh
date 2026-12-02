#!/usr/bin/env bash
# Rolls a new backend image out to the AWS stand (ECS): migrations first, then api, worker, document worker and quiz worker.
# Does nothing when the stand is down: it is created and destroyed by Terraform, and on the next
# "terraform apply" it starts with the latest tag anyway (read from SSM).
set -euo pipefail

: "${IMAGE:?IMAGE is required}"
CLUSTER="${CLUSTER:-atrium}"

status=$(aws ecs describe-services --cluster "$CLUSTER" --services api \
  --query 'services[0].status' --output text 2>/dev/null || echo "NONE")
if [ "$status" != "ACTIVE" ]; then
  echo "Stand is down (api service: $status). The image is in ECR, nothing to deploy."
  exit 0
fi

# Registers a copy of the current task definition with the new image, prints the new ARN
register() {
  aws ecs describe-task-definition --task-definition "$1" --query taskDefinition --output json \
    | jq --arg image "$IMAGE" '.containerDefinitions[0].image = $image
        | del(.taskDefinitionArn, .revision, .status, .requiresAttributes, .compatibilities,
              .registeredAt, .registeredBy, .deregisteredAt)' > "/tmp/$1.json"
  aws ecs register-task-definition --cli-input-json "file:///tmp/$1.json" \
    --query taskDefinition.taskDefinitionArn --output text
}

api_td=$(register atrium-api)
worker_td=$(register atrium-worker)
document_td=$(register atrium-document-worker)
quiz_td=$(register atrium-quiz-worker)
echo "Registered $api_td, $worker_td, $document_td and $quiz_td"

# One-off task with the new image; same subnets and security group as the api service
network=$(aws ecs describe-services --cluster "$CLUSTER" --services api \
  --query 'services[0].networkConfiguration' --output json)

echo "Running migrations"
task=$(aws ecs run-task --cluster "$CLUSTER" --task-definition "$api_td" --launch-type FARGATE \
  --network-configuration "$network" \
  --overrides '{"containerOverrides":[{"name":"api","command":["alembic","upgrade","head"]}]}' \
  --query 'tasks[0].taskArn' --output text)
aws ecs wait tasks-stopped --cluster "$CLUSTER" --tasks "$task"
code=$(aws ecs describe-tasks --cluster "$CLUSTER" --tasks "$task" \
  --query 'tasks[0].containers[0].exitCode' --output text)
if [ "$code" != "0" ]; then
  echo "Migrations failed (exit code $code). Services keep the old version."
  exit 1
fi

aws ecs update-service --cluster "$CLUSTER" --service api --task-definition "$api_td" > /dev/null
aws ecs update-service --cluster "$CLUSTER" --service worker --task-definition "$worker_td" > /dev/null
aws ecs update-service --cluster "$CLUSTER" --service document-worker --task-definition "$document_td" > /dev/null
aws ecs update-service --cluster "$CLUSTER" --service quiz-worker --task-definition "$quiz_td" > /dev/null
echo "Waiting for the new version to become healthy"
aws ecs wait services-stable --cluster "$CLUSTER" --services api worker document-worker quiz-worker

# The circuit breaker may have rolled back to the old version: then the deploy failed
for pair in "api=$api_td" "worker=$worker_td" "document-worker=$document_td" "quiz-worker=$quiz_td"; do
  service="${pair%%=*}"
  current=$(aws ecs describe-services --cluster "$CLUSTER" --services "$service" \
    --query 'services[0].taskDefinition' --output text)
  if [ "$current" != "${pair#*=}" ]; then
    echo "The new version of $service did not start, ECS rolled back to $current"
    exit 1
  fi
done
echo "Deployed $IMAGE"
