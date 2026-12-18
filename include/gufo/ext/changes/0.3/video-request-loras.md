# LoRA specs on video requests

`VideoRequest` (`src/ext/video.hpp`) gains `std::vector<std::string> loras`:
optional LoRA specs, each `PATH` or `PATH:SCALE`, that a video model folds into
its transformer weights while loading each block. It defaults to empty, so
existing extensions keep their behaviour after rebuilding; a video model that
does not support LoRA may ignore the field. MiniMax H3 is the first consumer
(`--lora`, carried from gufo-org/gufo#2024).
