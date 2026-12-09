# Deployment Notes

## Hardware

CPU:
AMD Athlon Silver 3050U

RAM:
10 GB

Operating System:
Windows 11 Home Single Language 25H2


## Software

Docker Desktop

Apache Spark 3.5.3

Docker Compose

WSL2


## Cluster Configuration

Master:
spark-master

Workers:
spark-worker-1
spark-worker-2


## Resource Allocation

Worker cores:
1 core each

Worker memory:
1GB each


## Validation

Spark UI:
http://localhost:8080

Status:
ALIVE

Workers:
2