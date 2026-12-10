#include <dpu.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
int main(int argc, char** argv){
  int n = atoi(argv[1]); const char* prof = argc>2? argv[2] : "";
  struct dpu_set_t set; struct timespec a,b; clock_gettime(CLOCK_MONOTONIC,&a);
  dpu_error_t e = dpu_alloc(n, prof, &set);
  clock_gettime(CLOCK_MONOTONIC,&b);
  if (e != DPU_OK) { printf("n=%d prof='%s' alloc FAIL: %s\n", n, prof, dpu_error_to_string(e)); return 1; }
  uint32_t nr, nrr; dpu_get_nr_dpus(set,&nr); dpu_get_nr_ranks(set,&nrr);
  printf("n=%d prof='%s' ok dpus=%u ranks=%u t=%.2fs\n", n, prof, nr, nrr, (b.tv_sec-a.tv_sec)+(b.tv_nsec-a.tv_nsec)/1e9);
  dpu_free(set); return 0; }
