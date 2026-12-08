/* Read Darwin's lifetime physical-footprint high-water mark for a Unix peer. */
#include <err.h>
#include <inttypes.h>
#include <libproc.h>
#include <stdio.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

int main(int argc, char **argv) {
    struct sockaddr_un address = {.sun_family = AF_UNIX};
    if (argc != 2 || strlen(argv[1]) >= sizeof(address.sun_path))
        errx(1, "usage: daemon-footprint SOCKET");
    strcpy(address.sun_path, argv[1]);
    int connection = socket(AF_UNIX, SOCK_STREAM, 0);
    if (connection < 0 ||
        connect(connection, (const struct sockaddr *)&address, sizeof(address)) < 0)
        err(1, "connect");

    pid_t pid;
    socklen_t length = sizeof(pid);
    if (getsockopt(connection, SOL_LOCAL, LOCAL_PEERPID, &pid, &length) < 0)
        err(1, "LOCAL_PEERPID");
    if (length != sizeof(pid) || pid <= 1)
        errx(1, "invalid daemon PID");
    close(connection);

    struct rusage_info_v4 usage;
    if (proc_pid_rusage(pid, RUSAGE_INFO_V4, (rusage_info_t *)&usage) != 0)
        err(1, "proc_pid_rusage");
    if (usage.ri_lifetime_max_phys_footprint == 0)
        errx(1, "daemon peak footprint unavailable");
    printf("%" PRIu64 "\n", (uint64_t)usage.ri_lifetime_max_phys_footprint);
    return 0;
}
