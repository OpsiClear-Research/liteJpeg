#pragma once

// The installed TurboJPEG header uses a reserved identifier for its include guard.
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wreserved-macro-identifier"
#endif
#include <turbojpeg.h>
#if defined(__clang__)
#pragma clang diagnostic pop
#endif
