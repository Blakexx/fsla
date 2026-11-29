package(default_visibility = ["//visibility:public"])

#: THE PROFILER'S CLI, its target directory's own binary (the archive's `{binary}` at its root is a shell launcher of it):
#: warpline's runner finds it as `ncu` at `CUDA_HOME`, its directory
filegroup(name = "ncu", srcs = ["target/linux-desktop-glibc_2_11_3-x64/ncu"])

#: every file the CLI runs with: its target directory and the section files it reads; never the archive's GUI (`host/`)
filegroup(name = "files", srcs = glob(["target/linux-desktop-glibc_2_11_3-x64/**", "sections/**"]))
