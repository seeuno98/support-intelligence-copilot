# Connection Troubleshooting

For connection timeouts, confirm DNS resolution and outbound HTTPS access to the API endpoint. The default client timeout is 30 seconds. Retry transient failures with exponential backoff, but do not retry authentication errors.
