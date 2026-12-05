from django.urls import path
from django.views.generic import TemplateView
from api import views

urlpatterns = [
    path("", TemplateView.as_view(template_name="index.html")),
    path("api/challenge/", views.challenge),
    path("api/register/", views.register),
    path("api/login/", views.login_view),
    path("api/verify-otp/", views.verify_otp),
    path("api/logout/", views.logout_view),
    path("api/events/", views.events),
    path("api/scan-image/", views.scan_image),
]
