from django.contrib import admin
from .models import FaceProfile, LoginEvent


@admin.register(LoginEvent)
class LoginEventAdmin(admin.ModelAdmin):
    list_display = ("created", "user", "city", "action", "face", "match", "fake_prob", "risk", "reason")
    list_filter = ("action", "face")


@admin.register(FaceProfile)
class FaceProfileAdmin(admin.ModelAdmin):
    list_display = ("user", "samples", "fake_baseline", "created")
    exclude = ("embedding",)
