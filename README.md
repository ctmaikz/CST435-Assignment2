# CST435 Parallel and Cloud Computing Assignment 2

## Project Environment

This project uses Docker and Apache Spark to implement a distributed data processing environment.

## Architecture

The Spark cluster consists of:
- 1 Spark Master node
- 2 Spark Worker nodes

Deployment:
- Docker Desktop
- Apache Spark 3.5.3
- Docker Compose
- WSL2 backend

## Folder Structure
│
├───app (Spark application files)
├───dataset (Input datasets)
├───docker (Docker Compose configuration)
│       .env
│       docker-compose.yml
│
├───docs
├───output (Generated results)
├───report
└───screenshots


## Starting the Spark Cluster

Navigate to docker folder:
cd docker

Start cluster:
docker compose up -d

## Checking Cluster Status
docker ps

Spark Master UI: http://localhost:8080

## Running Spark Application

Example:
docker exec spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 /opt/spark-apps/application.py