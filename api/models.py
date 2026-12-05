from django.contrib.auth.models import User
from django.db import models


class FaceProfile(models.Model):
    """Enroll ke time ka chehra. Sirf 128-d embedding, photo store nahi hoti (biometric data hai, ise secret rakho)."""
    user = models.OneToOneField(User, on_delete=models.CASCADE, related_name="face_profile")
    embedding = models.JSONField()
    fake_baseline = models.FloatField(default=0)   # enroll frames par CNN ka avg fake score (is camera ka normal)
    samples = models.IntegerField(default=0)
    created = models.DateTimeField(auto_now_add=True)


class LoginEvent(models.Model):
    user = models.ForeignKey(User, on_delete=models.CASCADE)
    city = models.CharField(max_length=40)
    device = models.IntegerField()
    hour = models.IntegerField()
    gap = models.FloatField()
    risk = models.FloatField(default=0)
    face = models.CharField(max_length=10, blank=True)
    action = models.CharField(max_length=10)
    match = models.FloatField(default=0)        # face similarity (0..1)
    fake_prob = models.FloatField(default=0)    # CNN ka fake score
    ip = models.GenericIPAddressField(null=True, blank=True)
    reason = models.CharField(max_length=120, blank=True, default="")
    created = models.DateTimeField(auto_now_add=True)
