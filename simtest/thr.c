#include <dpu.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static int threads(){ FILE*f=fopen("/proc/self/status","r"); char l[256]; int t=-1; while(fgets(l,256,f)) if(!strncmp(l,"Threads:",8)) t=atoi(l+8); fclose(f); return t; }
int main(int argc,char**argv){ struct dpu_set_t s; if(dpu_alloc(atoi(argv[1]), argv[2], &s)!=DPU_OK){printf("fail\n");return 1;}
 printf("n=%s prof=%s threads=%d\n", argv[1], argv[2], threads()); dpu_free(s); return 0; }
