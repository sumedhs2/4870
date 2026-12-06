# ZedBoard file-transfer server

The course file-transfer application exposes the SD card over HTTP on the lab network. Start the application on the ZedBoard before sending requests. Use the IP address assigned to your board in place of `BOARD_IP`.

```sh
curl http://BOARD_IP/
curl http://BOARD_IP/data/image_0.bin --output image_0.bin
curl -X POST http://BOARD_IP/data/
curl -X POST --data-binary @image_0.bin http://BOARD_IP/data/image_0.bin
```

A GET on a directory lists its contents. POST to a path ending in `/` creates a directory. POST to a file stores the request body at that path. The server also implements a storage reformat command, which erases the card.
