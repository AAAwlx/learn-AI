```mermaid
flowchart TB
    C["Client"] --> H["HTTP API / Engine"]
    H --> T["TokenizerManager"]

    subgraph API["主进程与请求接入层"]
        H
        T
        T -->|tokenized request| IPC["ZMQ / Rust ring"]
    end

    subgraph GPU["Scheduler GPU Process"]
        RR["SchedulerRequestReceiver"]
        S["Scheduler"]
        Q["Waiting Queue / Batch Planner"]
        W["TpModelWorker"]
        MR["ModelRunner"]
        EX["Eager Runner / CUDA Graph / Model"]
        KV["KV Cache / Radix Cache"]
        OS["SchedulerOutputStreamer"]

        RR --> S
        S --> Q
        Q --> W
        W --> MR
        MR --> EX
        EX --> MR
        Q -->|allocate and update| KV
        MR -->|read and write KV| KV
        MR --> OS
    end

    IPC --> RR
    OS -->|generated tokens| D["Detokenizer"]
    D -->|streaming output| T
    T -->|response| C

    subgraph CTX["RuntimeContext in Each Process"]
        SA["ServerArgs"]
        RP["Resolution Pipeline"]
        CB["Published Config Bags"]
        RF["Runtime Flags / Forward Flags"]
        PT["Parallel Ranks / Groups"]
        RS["Streams / Buffers / Resources"]

        SA --> RP
        RP --> CB
    end

    CB -.-> T
    CB -.-> S
    CB -.-> MR
    RF -.-> MR
    PT -.-> S
    PT -.-> MR
    RS -.-> MR
```