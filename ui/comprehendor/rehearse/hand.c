#include <stdio.h>
#include <string.h>
#include <wayland-client.h>
#include "fi.h"
static struct org_kde_kwin_fake_input *f;
static void g(void*d,struct wl_registry*r,uint32_t n,const char*i,uint32_t v){if(!strcmp(i,"org_kde_kwin_fake_input"))f=wl_registry_bind(r,n,&org_kde_kwin_fake_input_interface,v<4?v:4);}
static void x(void*d,struct wl_registry*r,uint32_t n){}
static const struct wl_registry_listener l={g,x};
int main(){struct wl_display*d=wl_display_connect(0);if(!d)return 1;wl_registry_add_listener(wl_display_get_registry(d),&l,0);wl_display_roundtrip(d);if(!f){puts("no fake input");fflush(stdout);return 2;}
org_kde_kwin_fake_input_authenticate(f,"rehearsal","test");wl_display_roundtrip(d);puts("ready");fflush(stdout);char c;double a,b;
while(scanf(" %c %lf %lf",&c,&a,&b)==3){if(c=='m')org_kde_kwin_fake_input_pointer_motion_absolute(f,wl_fixed_from_double(a),wl_fixed_from_double(b));if(c=='b')org_kde_kwin_fake_input_button(f,(uint32_t)a,(uint32_t)b);if(c=='k')org_kde_kwin_fake_input_keyboard_key(f,(uint32_t)a,(uint32_t)b);wl_display_roundtrip(d);}return 0;}
