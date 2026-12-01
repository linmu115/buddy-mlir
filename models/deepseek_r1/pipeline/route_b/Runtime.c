#include <errno.h>
#include <limits.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>

// Read once, before any component worker starts. Ordinary buddy-codegen model
// libraries retain their own thread-pool policy.
void bj47_pool_options(int *pin, unsigned *spin_us) {
  const char *setting = getenv("BJ47_PIN_CORES");
  *pin = setting && strcmp(setting, "1") == 0;
  *spin_us = 0;
  setting = getenv("BJ47_SPIN_US");
  if (setting && *setting >= '0' && *setting <= '9') {
    char *end;
    errno = 0;
    unsigned long value = strtoul(setting, &end, 10);
    if (!errno && !*end && value <= UINT_MAX)
      *spin_us = (unsigned)value;
  }
}

#ifndef BJ47_FP32_COMPONENT
extern void buddy_arena_reset(void);
static pthread_mutex_t arena_lock = PTHREAD_MUTEX_INITIALIZER;
void bj47_begin_call(void) {
  pthread_mutex_lock(&arena_lock);
  buddy_arena_reset();
}
void bj47_end_call(void) {
#ifdef BJ47_CHECKED_HEAP
  buddy_arena_reset();
#endif
  pthread_mutex_unlock(&arena_lock);
}
#endif
