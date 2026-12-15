// include/basalt/hip_shim/cooperative_groups.h - HIP's cooperative groups (which name the cluster types; AMD has no clusters, and
// code that reaches into another block's shared memory is trapped at its asm).
#pragma once
#include <hip/hip_cooperative_groups.h>
